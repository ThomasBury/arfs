"""Run the selection benchmark against the ARFS wheel in this interpreter."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from fcntl import LOCK_EX, LOCK_NB, flock
from importlib.metadata import distribution, distributions
from itertools import islice
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, mean_poisson_deviance, mean_squared_error

import arfs
from arfs.feature_selection import (
    BoostAGroota,
    GrootCV,
    Leshy,
    MinRedundancyMaxRelevance,
    VariableImportance,
)
from arfs.preprocessing import OrdinalEncoderPandas

HERE = Path(__file__).resolve().parent
# Python -I excludes the script directory as well as PYTHONPATH.
sys.path.insert(0, str(HERE))
from decisions import (
    GROUP_PANELS,
    GROUP_ROWS,
    GROUP_SEEDS,
    MATCHED_PANELS,
    PANELS,
    SELECTORS,
    collect,
    recommendation,
)
from designs import (
    DEPENDENT_SCENARIOS,
    GROUP_SCENARIOS,
    SCENARIOS,
    STRESS_SCENARIOS,
    data,
    fixed_groups,
    group_metrics,
    selection_metrics,
    split,
)
from learners import (
    TREE_BUDGET,
    default_parameters,
    estimator,
    objective,
    parameters,
    peak_rss_bytes,
    tree_counts,
)

PROFILES = {
    "smoke": (2, 800),
    "full": (20, 2400),
    "decision": (20, 2400),
    "m03-ablation": (20, 2400),
    "m04-decision": (20, 2400),
    "m03-groups": (len(GROUP_SEEDS), GROUP_ROWS),
}
# Registered M03-B B1 arms: explicit GrootCV learner overrides on the 8.1.1 wheel.
ABLATION_ARMS = {
    "defaults": {},
    "leaf3": {"min_data_in_leaf": 3},
    "leaf10": {"min_data_in_leaf": 10},
    "leaf3_bin1": {"min_data_in_leaf": 3, "min_data_in_bin": 1},
    "leaf10_bin1": {"min_data_in_leaf": 10, "min_data_in_bin": 1},
}
INSTALLED_PROFILES = {"full", "decision", "m03-ablation", "m03-groups", "m04-decision"}
SMOKE_SCENARIOS = ("null", "signal", "mixed", "poisson")
DECISION_SEEDS = tuple(range(100, 120))
M04_SEEDS = tuple(range(300, 320))
DECISION_PROFILES = {"decision", "m04-decision"}
LESHY_DECISION_ITERATIONS = 12
METHODS = (
    "Leshy",
    "GrootCV",
    "BoostAGroota",
    "VariableImportance",
    "MRMR",
    "BorutaPy",
    "PowerShap",
    "ProbeFeatureSelection",
    "PermutationImportance",
)
THREADS = dict.fromkeys(
    (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
        "NUMBA_NUM_THREADS",
    ),
    "1",
)
POWER_ENV = HERE / "powershap" / ".venv" / "bin" / "python"
SCORES = {
    "classification": "neg_log_loss",
    "regression": "neg_mean_squared_error",
    "poisson": "neg_mean_poisson_deviance",
}


def decision_cells(seeds=DECISION_SEEDS):
    rows = PROFILES["decision"][1]
    for panel in PANELS:
        for scenario in (*SCENARIOS, *STRESS_SCENARIOS):
            if panel == "defaults" and scenario in STRESS_SCENARIOS:
                continue
            tasks = (
                ("poisson",)
                if scenario == "poisson"
                else ("regression", "classification")
            )
            methods = (*SELECTORS, "BoostAGroota") if panel != "defaults" else SELECTORS
            for task in tasks:
                for seed in seeds:
                    for method in methods:
                        yield {
                            "panel": panel,
                            "scenario": scenario,
                            "task": task,
                            "seed": seed,
                            "method": method,
                            "rows": rows,
                        }
    for scenario in GROUP_SCENARIOS:
        for task in ("regression", "classification"):
            for seed in seeds:
                for method in SELECTORS:
                    yield {
                        "panel": "groups",
                        "scenario": scenario,
                        "task": task,
                        "seed": seed,
                        "method": method,
                        "rows": rows,
                    }
                    if scenario == "group_singletons":
                        yield {
                            "panel": "group_features",
                            "scenario": scenario,
                            "task": task,
                            "seed": seed,
                            "method": method,
                            "rows": rows,
                        }


def m04_cells(seeds=M04_SEEDS):
    """The M02 decision fits on fresh seeds, with one learner in the defaults panel."""
    for cell in decision_cells(seeds):
        if cell["panel"] == "defaults":
            cell["lgbm_params"] = {}
        yield cell


def ablation_cells():
    seeds, rows = PROFILES["m03-ablation"]
    for scenario in SCENARIOS:
        tasks = (
            ("poisson",) if scenario == "poisson" else ("regression", "classification")
        )
        for task in tasks:
            for seed in range(seeds):
                for arm, overrides in ABLATION_ARMS.items():
                    yield {
                        "panel": arm,
                        "scenario": scenario,
                        "task": task,
                        "seed": seed,
                        "method": "GrootCV",
                        "rows": rows,
                        "lgbm_params": overrides,
                    }


def group_cells():
    """Registered M03-C fits, run once per wheel."""
    for panel in GROUP_PANELS:
        for scenario in GROUP_SCENARIOS:
            for task in ("regression", "classification"):
                for seed in GROUP_SEEDS:
                    yield {
                        "panel": panel,
                        "scenario": scenario,
                        "task": task,
                        "seed": seed,
                        "method": "GrootCV",
                        "rows": PROFILES["m03-groups"][1],
                    }


def cells(profile):
    if profile == "decision":
        yield from decision_cells()
        return
    if profile == "m04-decision":
        yield from m04_cells()
        return
    if profile == "m03-ablation":
        yield from ablation_cells()
        return
    if profile == "m03-groups":
        yield from group_cells()
        return
    seeds, rows = PROFILES[profile]
    for scenario in SMOKE_SCENARIOS if profile == "smoke" else SCENARIOS:
        tasks = (
            ("poisson",) if scenario == "poisson" else ("regression", "classification")
        )
        for task in tasks:
            for seed in range(seeds):
                for method in METHODS:
                    yield {
                        "scenario": scenario,
                        "task": task,
                        "seed": seed,
                        "method": method,
                        "rows": rows,
                    }


def predict_loss(
    task, seed, X_train, X_test, y_train, y_test, w_train, w_test, columns
):
    X_fit, X_eval = X_train[columns], X_test[columns]
    if columns:
        model = estimator(task, seed, 40)
    else:
        model = DummyClassifier() if task == "classification" else DummyRegressor()
    model.fit(X_fit, y_train, sample_weight=w_train)
    return score_loss(task, model, X_eval, y_test, w_test)


def score_loss(task, model, X, y, weights):
    if task == "classification":
        return log_loss(y, model.predict_proba(X), labels=[0, 1], sample_weight=weights)
    predicted = model.predict(X)
    loss = mean_poisson_deviance if task == "poisson" else mean_squared_error
    return loss(y, predicted, sample_weight=weights)


def permutation_loss(task, model, X, y, weights, members, rng, repeats):
    """Mean loss after jointly permuting the supplied validation columns."""
    shuffled = X.copy()
    losses = []
    for _ in range(repeats):
        order = rng.permutation(len(X))
        for column in members:
            shuffled[column] = X[column].array.take(order)
        losses.append(score_loss(task, model, shuffled, y, weights))
    return float(np.mean(losses))


def grouped_permutation(task, seed, X, y, weights, folds, groups, repeats=5):
    """Rank declared groups by validation loss increase with fixed fold models."""
    rng = np.random.default_rng(seed)
    scores = dict.fromkeys(groups, 0.0)
    for train, valid in folds:
        model = estimator(task, seed, 192 // len(folds))
        model.fit(
            X.iloc[train],
            y.iloc[train],
            sample_weight=None if weights is None else weights[train],
        )
        X_val, y_val = X.iloc[valid], y.iloc[valid]
        w_val = None if weights is None else weights[valid]
        baseline = score_loss(task, model, X_val, y_val, w_val)
        for group, members in groups.items():
            perturbed = permutation_loss(
                task, model, X_val, y_val, w_val, members, rng, repeats
            )
            scores[group] += (perturbed - baseline) / len(folds)
    return dict(sorted(scores.items(), key=lambda item: -item[1]))


def numeric_codes(X):
    return X.apply(
        lambda column: (
            column.cat.codes
            if isinstance(column.dtype, pd.CategoricalDtype)
            else column
        )
    )


def decision_selector(method, task, seed, panel, folds, groups, lgbm_params=None):
    if panel == "defaults":
        if method == "Leshy":
            learner = None
            if lgbm_params is not None:
                learner = {**default_parameters(task, seed), **lgbm_params}
            return Leshy(estimator(task, seed, 100, learner), random_state=seed)
        return GrootCV(
            objective=objective(task),
            folds=folds,
            n_jobs=1,
            lgbm_params={"seed": seed, **(lgbm_params or {})},
            random_state=seed,
            groups=groups,
        )

    budget = int(panel) if panel in MATCHED_PANELS else 192
    if method == "Leshy":
        return Leshy(
            estimator(task, seed, budget // LESHY_DECISION_ITERATIONS),
            max_iter=LESHY_DECISION_ITERATIONS,
            random_state=seed,
            groups=groups,
        )
    if method == "GrootCV":
        options = dict(parameters(task, seed), num_iterations=budget // len(folds))
        return GrootCV(
            objective=objective(task),
            folds=folds,
            n_iter=1,
            n_jobs=1,
            lgbm_params=options,
            random_state=seed,
            groups=groups,
        )
    return BoostAGroota(
        estimator(task, seed, budget // 6), iters=6, max_rounds=1, random_state=seed
    )


def select(method, task, seed, X, y, weights, folds, n_relevant, fit_reasons):
    if method == "Leshy":
        selector = Leshy(estimator(task, seed, 12), max_iter=8, random_state=seed)
    elif method == "GrootCV":
        options = dict(parameters(task, seed), num_iterations=TREE_BUDGET // len(folds))
        selector = GrootCV(
            objective=objective(task),
            folds=folds,
            n_iter=1,
            n_jobs=1,
            lgbm_params=options,
            random_state=seed,
        )
    elif method == "BoostAGroota":
        selector = BoostAGroota(
            estimator(task, seed, 16), iters=3, max_rounds=2, random_state=seed
        )
    elif method == "VariableImportance":
        options = dict(parameters(task, seed), n_estimators=TREE_BUDGET)
        selector = VariableImportance(
            task="classification" if task == "classification" else "regression",
            encode=False,
            lgb_kwargs=options,
        )
    elif method == "MRMR":
        if n_relevant == 0:
            return []
        selector = MinRedundancyMaxRelevance(
            n_relevant,
            task="classification" if task == "classification" else "regression",
            show_progress=False,
            n_jobs=1,
            random_state=seed,
        )
    elif method == "BorutaPy":
        from boruta import BorutaPy

        model = estimator(task, seed, 12)
        mask = (
            BorutaPy(model, n_estimators=12, max_iter=9, random_state=seed)
            .fit(numeric_codes(X).to_numpy(), y.to_numpy())
            .support_
        )
        return X.columns[mask].tolist()
    elif method == "ProbeFeatureSelection":
        from feature_engine.selection import ProbeFeatureSelection

        selector = ProbeFeatureSelection(
            estimator(task, seed, TREE_BUDGET // len(folds)),
            scoring=SCORES[task],
            cv=folds,
            random_state=seed,
        )
        return list(selector.fit(numeric_codes(X), y).get_feature_names_out())
    else:
        train, valid = folds[-1]
        model = estimator(task, seed, TREE_BUDGET)
        fit_weights = None if weights is None else weights[train]
        score_weights = None if weights is None else weights[valid]
        model.fit(X.iloc[train], y.iloc[train], sample_weight=fit_weights)
        importance = permutation_importance(
            model,
            X.iloc[valid],
            y.iloc[valid],
            scoring=SCORES[task],
            sample_weight=score_weights,
            random_state=seed,
            n_repeats=5,
            n_jobs=1,
        )
        return X.columns[
            importance.importances_mean > 2 * importance.importances_std
        ].tolist()

    selector.fit(X, y, sample_weight=weights)
    fit_reasons.extend(getattr(selector, "exploratory_reasons_", ()))
    return list(selector.get_feature_names_out())


def powershap(task, seed, X, y, folds):
    if not POWER_ENV.is_file():
        return {
            "status": "unavailable",
            "reason": "PowerShap's isolated Python 3.12 environment is missing",
        }
    request = {
        "task": task,
        "seed": seed,
        "columns": X.columns.tolist(),
        "data": numeric_codes(X).to_numpy().tolist(),
        "target": y.tolist(),
        "folds": [(train.tolist(), valid.tolist()) for train, valid in folds],
    }
    proc = subprocess.run(
        [str(POWER_ENV), "-I", str(HERE / "powershap" / "runner.py")],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


def uses_defaults(cell):
    return cell.get("panel") in {"defaults", "group_defaults"} or "lgbm_params" in cell


def run_cell(cell):
    scenario, task, seed, method = (
        cell[key] for key in ("scenario", "task", "seed", "method")
    )
    design = data(task, scenario, seed, cell["rows"])
    panel = cell.get("panel")
    # A cell with lgbm_params uses GrootCV's default learner plus those overrides.
    defaults = uses_defaults(cell)
    X, y, weights, _, relevant = design
    train, test, folds = split(task, scenario, seed, design)
    encoder = OrdinalEncoderPandas(return_pandas_categorical=True)
    X_train = encoder.fit_transform(X.iloc[train])
    X_test = encoder.transform(X.iloc[test])
    w_train, w_test = (
        (None, None) if weights is None else (weights[train], weights[test])
    )
    y_train, y_test = y.iloc[train], y.iloc[test]
    truth = set().union(*relevant)
    exploratory = []
    fit_reasons = []
    consumes_weights = method not in {"BorutaPy", "PowerShap", "ProbeFeatureSelection"}
    if weights is not None and not consumes_weights:
        exploratory.append("selector does not consume observation weights")
    if scenario in DEPENDENT_SCENARIOS and method not in {
        "MRMR",
        "VariableImportance",
    }:
        exploratory.append(
            "row-wise perturbations do not preserve group or time dependence"
        )
    if exploratory:
        warnings.warn(
            f"Exploratory {scenario}/{method}: {', '.join(exploratory)}",
            UserWarning,
            stacklevel=2,
        )

    def loss(columns):
        return predict_loss(
            task, seed, X_train, X_test, y_train, y_test, w_train, w_test, columns
        )

    declared = (
        fixed_groups(scenario, X_train.columns)
        if panel in {*GROUP_PANELS, "group_features"}
        else None
    )
    with redirect_stdout(sys.stderr):
        if method == "GroupedPermutation":
            with tree_counts() as counts:
                started = perf_counter()
                ranks = grouped_permutation(
                    task, seed, X_train, y_train, w_train, folds, declared
                )
                elapsed = perf_counter() - started
            peak = peak_rss_bytes()
            comparisons = {}
            for selector, count in cell["selected_group_counts"].items():
                kept = set().union(
                    *(set(declared[group]) for group in list(ranks)[:count])
                )
                selected = [column for column in X_train if column in kept]
                comparisons[selector] = {
                    "selected": selected,
                    **selection_metrics(selected, relevant),
                    **group_metrics(selected, declared, relevant),
                    "held_out_loss": loss(selected),
                }
            return {
                **cell,
                "status": "ok",
                "ranks": ranks,
                "wall_seconds": elapsed,
                "peak_rss_bytes": peak,
                "trees_fitted": sum(counts),
                "stopped_resolved": False,
                "comparisons": comparisons,
                "exploratory": exploratory,
                "train_rows": len(train),
                "inner_training_rows": [len(indices) for indices, _ in folds],
                "declared_groups": declared,
            }
        if method == "PowerShap":
            measurement = powershap(task, seed, X_train, y_train, folds)
        else:
            shapes = set()
            with tree_counts(
                fixed_rounds=not defaults
                and method in {"GrootCV", "VariableImportance"},
                training_shapes=shapes if panel else None,
            ) as counts:
                started = perf_counter()
                try:
                    if panel:
                        fit_folds = (
                            None
                            if defaults and scenario not in DEPENDENT_SCENARIOS
                            else folds
                        )
                        fitted = decision_selector(
                            method,
                            task,
                            seed,
                            "defaults" if defaults else panel,
                            fit_folds,
                            declared if panel in GROUP_PANELS else None,
                            cell.get("lgbm_params"),
                        )
                        fitted.fit(X_train, y_train, sample_weight=w_train)
                        selected = list(fitted.get_feature_names_out())
                        fit_reasons.extend(getattr(fitted, "exploratory_reasons_", ()))
                    else:
                        selected = select(
                            method,
                            task,
                            seed,
                            X_train,
                            y_train,
                            w_train,
                            folds,
                            len(truth),
                            fit_reasons,
                        )
                except ModuleNotFoundError as error:
                    if error.name not in {"boruta", "feature_engine"}:
                        raise
                    return {**cell, "status": "unavailable", "reason": str(error)}
                measurement = {
                    "selected": selected,
                    "wall_seconds": perf_counter() - started,
                    "peak_rss_bytes": peak_rss_bytes(),
                    "trees_fitted": sum(counts),
                }
                if panel:
                    measurement["fit_shapes"] = sorted(shapes)
                    # Leshy ends before its cap only once no unit is undecided.
                    measurement["stopped_resolved"] = (
                        method == "Leshy" and fitted.n_iter_ < fitted.max_iter
                    )
        if measurement.get("status") == "unavailable":
            return {**cell, **measurement}
        selected = measurement["selected"]
        if len(set(selected)) != len(selected) or not set(selected).issubset(X.columns):
            raise ValueError(f"Invalid selection for {cell}: {selected}")

        result = {
            **cell,
            **measurement,
            **selection_metrics(selected, relevant),
            "status": "ok",
            "held_out_loss": loss(selected),
            "all_features_loss": loss(X.columns.tolist()),
            "true_features_loss": loss([name for name in X if name in truth]),
            "exploratory": exploratory + fit_reasons,
        }
        if panel:
            result.update(train_rows=len(train), fit_exploratory_reasons=fit_reasons)
        if declared is not None:
            result.update(
                group_metrics(selected, declared, relevant), declared_groups=declared
            )
        return result


def metadata(profile):
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, timeout=10
    ).strip()
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    files = (
        "selection.py",
        "designs.py",
        "learners.py",
        "decisions.py",
        "report.py",
        "powershap/runner.py",
        "powershap/uv.lock",
    )
    package = distribution("arfs")
    direct_url = json.loads(package.read_text("direct_url.json") or "{}")
    archive_sha256 = direct_url.get("archive_info", {}).get("hashes", {}).get("sha256")
    source_url = urlsplit(direct_url.get("url", ""))
    if not archive_sha256 and source_url.scheme == "file":
        wheel = Path(unquote(source_url.path))
        if wheel.suffix == ".whl" and wheel.is_file():
            with wheel.open("rb") as archive:
                archive_sha256 = hashlib.file_digest(archive, "sha256").hexdigest()
    module = Path(arfs.__file__).resolve()
    prefix = Path(sys.prefix).resolve()
    installed = module.is_relative_to(prefix)
    if profile in INSTALLED_PROFILES and not installed:
        raise ValueError(f"The {profile} benchmark requires an installed ARFS wheel.")
    seeds = {
        "decision": DECISION_SEEDS,
        "m03-groups": GROUP_SEEDS,
        "m04-decision": M04_SEEDS,
    }.get(profile, range(PROFILES[profile][0]))
    protocol = {
        "profile": profile,
        "seeds_per_cell": PROFILES[profile][0],
        "seeds": list(seeds),
        "git_sha": sha,
        "arfs_build": {
            "version": package.version,
            "installed": installed,
            "module": str(module.relative_to(prefix)) if installed else module.name,
            "record_sha256": hashlib.sha256(
                (package.read_text("RECORD") or "").encode()
            ).hexdigest(),
            "archive_sha256": archive_sha256,
        },
        "harness_files": {
            file: hashlib.sha256((HERE / file).read_bytes()).hexdigest()
            for file in files
        },
        "python": sys.version,
        "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
        "cpu": cpu,
        "threads": THREADS,
        "workers": 1 if profile == "smoke" else min(os.cpu_count() or 1, 4),
        "tree_budget": TREE_BUDGET,
    }
    if profile == "m03-ablation":
        protocol.update(
            fit_settings={"GrootCV": {"arms": ABLATION_ARMS, "settings": "defaults"}},
            registration_sha256=hashlib.sha256(
                (HERE / "DECISIONS.md").read_bytes()
            ).hexdigest(),
        )
    if profile == "m03-groups":
        protocol.update(
            fit_settings={
                "groups": {"folds_per_fit": 3, "trees": 192, "fixed_rounds": True},
                "group_defaults": "defaults",
            },
            registration_sha256=hashlib.sha256(
                (HERE / "DECISIONS.md").read_bytes()
            ).hexdigest(),
        )
    if profile in DECISION_PROFILES:
        protocol.update(
            tree_budgets=list(map(int, MATCHED_PANELS)),
            fit_settings={
                "Leshy": {
                    "max_iter": LESHY_DECISION_ITERATIONS,
                    "alpha": 0.05,
                    "perc": 90,
                },
                "GrootCV": {"folds_per_fit": 3, "fixed_rounds": True},
                "BoostAGroota": {"iters": 6, "max_rounds": 1},
                "GroupedPermutation": {"repeats": 5, "trees_per_fold": 64},
            },
            registration_sha256=hashlib.sha256(
                (HERE / "DECISIONS.md").read_bytes()
            ).hexdigest(),
        )
    if profile == "m04-decision":
        protocol["fit_settings"]["defaults"] = {
            "learner": "GrootCV's default LightGBM parameters",
            "leshy_trees": 100,
        }
    return protocol


def run(profile, output):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "results.json"
    protocol = metadata(profile)
    worker = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker"]
    env = dict(os.environ, **THREADS)

    def cell_key(row):
        return (
            row.get("panel"),
            row["scenario"],
            row["task"],
            row["seed"],
            row["method"],
        )

    with (
        (output / "workers.log").open("a") as log,
        ThreadPoolExecutor(max_workers=protocol["workers"]) as executor,
    ):
        flock(log, LOCK_EX | LOCK_NB)
        records = {}
        if destination.exists():
            existing = json.loads(destination.read_text())
            if existing["protocol"] != protocol:
                raise ValueError(
                    f"Existing results in {output} use a different benchmark protocol"
                )
            records = {cell_key(row): row for row in existing["results"]}
        completed = {key for key, row in records.items() if row["status"] == "ok"}

        def checkpoint():
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {"protocol": protocol, "results": list(records.values())},
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            temporary.replace(destination)

        def run_worker(cell):
            return subprocess.run(
                worker,
                input=json.dumps(cell),
                text=True,
                capture_output=True,
                env=env,
                timeout=900 if uses_defaults(cell) else 180,
                check=False,
            )

        def execute(jobs):
            pending = (cell for cell in jobs if cell_key(cell) not in completed)
            processed = len(records)
            while batch := list(islice(pending, protocol["workers"])):
                for cell, proc in zip(
                    batch, executor.map(run_worker, batch), strict=True
                ):
                    log.write(proc.stderr)
                    key = cell_key(cell)
                    if proc.returncode:
                        log.flush()
                        checkpoint()
                        raise RuntimeError(
                            f"Benchmark worker failed for {key}. See {log.name}."
                        )
                    records[key] = json.loads(proc.stdout)
                    processed += 1
                    if processed % len(METHODS) == 0:
                        checkpoint()

        execute(cells(profile))
        if profile in DECISION_PROFILES:
            checkpoint()
            execute(permutation_cells(records))
            checkpoint()
            cohorts = collect(records.values())
            serial_panels = {
                panel
                for panel in PANELS
                if recommendation(cohorts, protocol["seeds"], panel)["status"]
                == "serial runtime required"
            }
            for cell in cells(profile):
                if (
                    cell["panel"] not in serial_panels
                    or cell["method"] not in SELECTORS
                    or cell["scenario"] not in SCENARIOS
                ):
                    continue
                row = records[cell_key(cell)]
                if "serial_wall_seconds" in row:
                    continue
                proc = run_worker(cell)
                log.write(proc.stderr)
                if proc.returncode:
                    raise RuntimeError(
                        f"Serial benchmark worker failed for {cell_key(cell)}. See {log.name}."
                    )
                measured = json.loads(proc.stdout)
                if any(
                    measured[key] != row[key] for key in ("trees_fitted", "selected")
                ):
                    raise ValueError(
                        f"Serial run changed the fitted outcome for {cell_key(cell)}."
                    )
                row["serial_wall_seconds"] = measured["wall_seconds"]
                checkpoint()
        checkpoint()
    return destination


def permutation_cells(records):
    """Use each group's SHAP selection size to evaluate its paired ranking."""
    for (panel, scenario, task, seed, method), row in list(records.items()):
        if panel != "groups" or method != "Leshy":
            continue
        counts = {
            name: records[(panel, scenario, task, seed, name)]["selected_groups"]
            for name in SELECTORS
        }
        yield {
            "panel": panel,
            "scenario": scenario,
            "task": task,
            "seed": seed,
            "method": "GroupedPermutation",
            "rows": row["rows"],
            "selected_group_counts": counts,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        json.dump(run_cell(json.load(sys.stdin)), sys.stdout, allow_nan=False)
    elif args.profile and args.output:
        print(run(args.profile, args.output))
    else:
        parser.error("--profile and --output are required")


if __name__ == "__main__":
    main()
