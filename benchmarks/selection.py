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
from designs import SCENARIOS, data, selection_metrics, split
from learners import (
    TREE_BUDGET,
    estimator,
    objective,
    parameters,
    peak_rss_bytes,
    tree_counts,
)

PROFILES = {"smoke": (2, 800), "full": (20, 2400)}
SMOKE_SCENARIOS = ("null", "signal", "mixed", "poisson")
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


def cells(profile):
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
    if task == "classification":
        return log_loss(
            y_test, model.predict_proba(X_eval), labels=[0, 1], sample_weight=w_test
        )
    predicted = model.predict(X_eval)
    loss = mean_poisson_deviance if task == "poisson" else mean_squared_error
    return loss(y_test, predicted, sample_weight=w_test)


def numeric_codes(X):
    return X.apply(
        lambda column: (
            column.cat.codes
            if isinstance(column.dtype, pd.CategoricalDtype)
            else column
        )
    )


def select(method, task, seed, X, y, weights, folds, n_relevant):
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

    return list(selector.fit(X, y, sample_weight=weights).get_feature_names_out())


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


def run_cell(cell):
    scenario, task, seed, method = (
        cell[key] for key in ("scenario", "task", "seed", "method")
    )
    design = data(task, scenario, seed, cell["rows"])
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
    consumes_weights = method not in {"BorutaPy", "PowerShap", "ProbeFeatureSelection"}
    if weights is not None and not consumes_weights:
        exploratory.append("selector does not consume observation weights")
    if scenario in {"clustered", "temporal"} and method not in {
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

    with redirect_stdout(sys.stderr):
        if method == "PowerShap":
            measurement = powershap(task, seed, X_train, y_train, folds)
        else:
            with tree_counts(
                fixed_rounds=method in {"GrootCV", "VariableImportance"}
            ) as counts:
                started = perf_counter()
                try:
                    selected = select(
                        method, task, seed, X_train, y_train, w_train, folds, len(truth)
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
        if measurement.get("status") == "unavailable":
            return {**cell, **measurement}
        selected = measurement["selected"]
        if len(set(selected)) != len(selected) or not set(selected).issubset(X.columns):
            raise ValueError(f"Invalid selection for {cell}: {selected}")

        def loss(columns):
            return predict_loss(
                task, seed, X_train, X_test, y_train, y_test, w_train, w_test, columns
            )

        return {
            **cell,
            **measurement,
            **selection_metrics(selected, relevant),
            "status": "ok",
            "held_out_loss": loss(selected),
            "all_features_loss": loss(X.columns.tolist()),
            "true_features_loss": loss([name for name in X if name in truth]),
            "exploratory": exploratory,
        }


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
    if profile == "full" and not installed:
        raise ValueError("The full benchmark requires an installed ARFS wheel.")
    return {
        "profile": profile,
        "seeds_per_cell": PROFILES[profile][0],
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


def run(profile, output):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "results.json"
    protocol = metadata(profile)
    worker = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker"]
    env = dict(os.environ, **THREADS)

    def cell_key(row):
        return row["scenario"], row["task"], row["seed"], row["method"]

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
                timeout=180,
                check=False,
            )

        pending = (cell for cell in cells(profile) if cell_key(cell) not in completed)
        processed = len(records)
        while batch := list(islice(pending, protocol["workers"])):
            for cell, proc in zip(batch, executor.map(run_worker, batch), strict=True):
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
        checkpoint()
    return destination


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
