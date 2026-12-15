"""Capture public shadow-selector diagnostics from an installed ARFS wheel."""

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor

import arfs
from arfs.feature_selection import GrootCV, Leshy
from arfs.preprocessing import OrdinalEncoderPandas

sys.path.insert(0, str(Path(__file__).resolve().parent))
from designs import data, split
from learners import TREE_BUDGET, estimator, objective, parameters, tree_counts
from selection import cells


def diagnostics(model):
    info = {
        "support": model.get_support().tolist(),
        "selected": model.selected_features_.tolist(),
        "output_names": model.get_feature_names_out().tolist(),
        "rank": model.ranking_.tolist(),
        "rank_absolutes": model.ranking_absolutes_,
    }
    if isinstance(model, Leshy):
        info.update(
            count=model.n_iter_,
            weak=model.support_weak_.tolist(),
            history=[
                [None if np.isnan(value) else value for value in row]
                for row in model.imp_real_hist
            ],
            threshold=model.sha_max,
        )
    else:
        info.update(
            fold_columns=model.cv_df.columns.tolist(),
            fold_features=model.cv_df["feature"].tolist(),
            fold_scores=model.cv_df.drop(columns="feature").to_numpy().tolist(),
            threshold=model.sha_cutoff,
        )
    return info


def smoke():
    for cell in cells("smoke"):
        method = cell["method"]
        if method not in {"Leshy", "GrootCV"}:
            continue
        scenario, task, seed, rows = (
            cell[k] for k in ("scenario", "task", "seed", "rows")
        )
        design = data(task, scenario, seed, rows)
        X, y, weights, _, _ = design
        train, _, folds = split(task, scenario, seed, design)
        X = OrdinalEncoderPandas(return_pandas_categorical=True).fit_transform(
            X.iloc[train]
        )
        if method == "Leshy":
            model = Leshy(estimator(task, seed, 12), max_iter=8, random_state=seed)
        else:
            options = dict(
                parameters(task, seed), num_iterations=TREE_BUDGET // len(folds)
            )
            model = GrootCV(
                objective=objective(task),
                folds=folds,
                n_iter=1,
                n_jobs=1,
                lgbm_params=options,
                random_state=seed,
            )
        with tree_counts(fixed_rounds=method == "GrootCV"):
            model.fit(
                X,
                y.iloc[train],
                sample_weight=None if weights is None else weights[train],
            )
        yield f"smoke/{scenario}/{task}/{seed}/{method}", diagnostics(model)


def known_truth():
    for seed in range(3):
        X, y = make_friedman1(
            n_samples=600, n_features=10, noise=1.0, random_state=seed
        )
        X = np.hstack([X, np.random.default_rng(seed).uniform(size=(600, 10))])
        X = pd.DataFrame(
            X,
            columns=[f"inf_{i}" for i in range(5)] + [f"noise_{i}" for i in range(15)],
        )
        y = pd.Series(y)
        for name, options, rounds in (
            ("standard", {}, None),
            ("early_stopping", {"n_estimators": 1000}, 20),
        ):
            model = Leshy(
                lgb.LGBMRegressor(n_jobs=1, verbose=-1, **options),
                max_iter=30,
                random_state=seed,
                early_stopping_rounds=rounds,
            )
            yield f"friedman/{seed}/Leshy/{name}", diagnostics(model.fit(X, y))
        model = GrootCV(
            objective="rmse",
            n_folds=3,
            n_iter=2,
            n_jobs=1,
            lgbm_params={"deterministic": True, "seed": seed},
            random_state=seed,
        )
        yield f"friedman/{seed}/GrootCV", diagnostics(model.fit(X, y))
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(300, 10))).add_prefix("noise_")
        model = GrootCV(
            objective="rmse",
            n_folds=5,
            n_iter=4,
            n_jobs=1,
            lgbm_params={"deterministic": True, "seed": seed},
            random_state=seed,
        )
        yield (
            f"known_null/{seed}/GrootCV",
            diagnostics(model.fit(X, pd.Series(rng.normal(size=300)))),
        )


def extra_paths():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(240, 6))).add_prefix("x")
    y = pd.Series(5 * X.x0 - X.x1 + rng.normal(size=len(X)))
    for importance in ("pimp", "native"):
        model = Leshy(
            estimator("regression", 42, 16),
            importance=importance,
            max_iter=12,
            random_state=42,
        )
        yield f"Leshy/{importance}", diagnostics(model.fit(X, y))
    model = Leshy(
        RandomForestRegressor(n_jobs=1, n_estimators=12, max_depth=3),
        max_iter=12,
        random_state=42,
    )
    yield "Leshy/random_forest", diagnostics(model.fit(X, y))
    y = pd.qcut(y, 3, labels=False)
    model = Leshy(
        lgb.LGBMClassifier(n_jobs=1, n_estimators=12, verbosity=-1),
        max_iter=12,
        random_state=42,
    )
    yield "Leshy/multiclass", diagnostics(model.fit(X, y))
    model = GrootCV(
        objective="multiclass",
        n_folds=3,
        n_iter=2,
        n_jobs=1,
        lgbm_params={"num_iterations": 12, "seed": 42},
        random_state=42,
    )
    yield "GrootCV/multiclass", diagnostics(model.fit(X, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="Compare two existing diagnostic captures."
    )
    args = parser.parse_args()
    if args.reference is not None:
        reference = json.loads(args.reference.read_text())
        candidate = json.loads(args.output.read_text())
        compare(reference, candidate)
        print(
            f"Matched {len(reference['diagnostics'])} diagnostic records against {args.reference}"
        )
        return
    if not Path(arfs.__file__).is_relative_to(Path(sys.prefix)):
        raise ValueError(f"Expected a wheel install, got {arfs.__file__}")
    records = {**dict(smoke()), **dict(known_truth()), **dict(extra_paths())}
    versions = {
        package: importlib.metadata.version(package)
        for package in (
            "arfs",
            "lightgbm",
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "shap",
            "statsmodels",
        )
    }
    args.output.write_text(
        json.dumps(
            {"versions": versions, "diagnostics": records}, indent=2, allow_nan=False
        )
        + "\n"
    )
    print(f"Captured {len(records)} selector fits in {args.output}")


def compare(reference, candidate):
    reference_versions = {
        name: version
        for name, version in reference["versions"].items()
        if name != "arfs"
    }
    candidate_versions = {
        name: version
        for name, version in candidate["versions"].items()
        if name != "arfs"
    }
    if reference_versions != candidate_versions:
        raise ValueError(
            "Compare diagnostics captured with the same dependency versions."
        )
    expected, actual = reference["diagnostics"], candidate["diagnostics"]
    if expected.keys() != actual.keys():
        raise ValueError("Diagnostic captures have different cases.")
    numeric = {"history", "fold_scores", "threshold"}
    for case, before in expected.items():
        after = actual[case]
        if before.keys() != after.keys():
            raise ValueError(f"Diagnostic fields differ for {case}.")
        for name, value in before.items():
            if name in numeric:
                reference_values = np.asarray(value, dtype=float)
                actual_values = np.asarray(after[name], dtype=float)
                if reference_values.shape != actual_values.shape:
                    raise ValueError(f"Diagnostic shape differs for {case}/{name}.")
                np.testing.assert_allclose(
                    actual_values,
                    reference_values,
                    rtol=0,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"{case}/{name}",
                )
            elif value != after[name]:
                raise ValueError(f"Diagnostic values differ for {case}/{name}.")


if __name__ == "__main__":
    main()
