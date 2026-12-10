"""Known-truth gate: each selector recovers planted signal and rejects planted noise.

Small designs and few seeds keep this fast. The thresholds sit far from the
behavior these fixes replaced: MRMR kept one of five correlated informative
features and picked noise second, BoostAGroota's defaults kept nearly every
noise column, and the lasso selected a noise column because of its location.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_friedman1

from arfs.feature_selection import BoostAGroota, GrootCV, Leshy
from arfs.feature_selection import MinRedundancyMaxRelevance as MRMR
from arfs.feature_selection.lasso import LassoFeatureSelection

SEEDS = range(3)


def informative(selected):
    return {str(c) for c in selected if str(c).startswith("inf")}


def noise(selected):
    return {str(c) for c in selected if str(c).startswith("noise")}


def friedman(seed, n=600):
    X, y = make_friedman1(n_samples=n, n_features=10, noise=1.0, random_state=seed)
    X = np.hstack([X, np.random.default_rng(seed).uniform(size=(n, 10))])
    columns = [f"inf_{i}" for i in range(5)] + [f"noise_{i}" for i in range(15)]
    return pd.DataFrame(X, columns=columns), pd.Series(y)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_mrmr_recovers_correlated_signal(task):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        k, n = 5, 2000
        # A shared factor gives pairwise correlation 0.5 with draws that do not
        # depend on the platform's linear algebra library.
        signal = np.sqrt(0.5) * (rng.normal(size=(n, 1)) + rng.normal(size=(n, k)))
        X = pd.DataFrame(
            np.hstack([signal, rng.normal(size=(n, 30))]),
            columns=[f"inf_{i}" for i in range(k)] + [f"noise_{j}" for j in range(30)],
        )
        y = signal.sum(axis=1) + rng.normal(scale=np.sqrt(k), size=n)
        if task == "classification":
            y = np.where(y > 0, "yes", "no")
        model = MRMR(k, task=task, show_progress=False).fit(X, pd.Series(y))
        # FCQ can trade one correlated informative feature for a noise feature
        # whose chance correlation with the selected set sits at the floor.
        assert len(informative(model.selected_features_)) >= k - 1


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_mrmr_picks_nominal_and_numeric_signal_before_noise(task):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        n = 2000
        z = rng.integers(0, 3, n)
        X = pd.DataFrame(
            {
                "inf_cat": pd.Categorical(np.array(["a", "b", "c"])[z]),
                "inf_num": rng.normal(size=n),
            }
        )
        for j in range(20):
            X[f"noise_{j}"] = rng.normal(size=n)
        y = (z == 1) + 0.5 * X.inf_num + rng.normal(size=n)
        if task == "classification":
            y = np.where(y > y.median(), "yes", "no")
        model = MRMR(3, task=task, show_progress=False).fit(X, pd.Series(y))
        assert set(model.selected_features_[:2]) == {"inf_cat", "inf_num"}


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_mrmr_keeps_a_fifteen_level_nominal_signal(task):
    # Its F is per degree of freedom and its chance redundancy is higher than a
    # numeric column's, so noise can come before it: over seeds 0-9 it was among
    # the first three picks in 9 in each task and fourth in seed 7, where 5.0.2
    # left it out of the first five in all 10 of each task.
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        n = 2000
        z = rng.integers(0, 15, n)
        effect = rng.normal(size=15)
        X = pd.DataFrame(
            {
                "inf_cat": pd.Categorical([f"l{v}" for v in z]),
                "inf_num": rng.normal(size=n),
            }
        )
        for j in range(20):
            X[f"noise_{j}"] = rng.normal(size=n)
        y = effect[z] + 0.5 * X.inf_num + rng.normal(size=n)
        if task == "classification":
            y = np.where(y > y.median(), "yes", "no")
        model = MRMR(3, task=task, show_progress=False).fit(X, pd.Series(y))
        assert set(model.selected_features_) >= {"inf_cat", "inf_num"}


def test_boostagroota_defaults_keep_signal_and_reject_most_noise():
    kept = []
    for seed in SEEDS:
        X, y = friedman(seed)
        learner = lgb.LGBMRegressor(
            n_estimators=100,
            n_jobs=1,
            deterministic=True,
            random_state=seed,
            verbosity=-1,
        )
        selector = BoostAGroota(learner, iters=5, random_state=seed).fit(X, y)
        assert informative(selector.selected_features_) == {
            f"inf_{i}" for i in range(5)
        }
        kept.append(len(noise(selector.selected_features_)))
    assert np.mean(kept) <= 3


def test_grootcv_keeps_signal_and_rejects_most_noise():
    kept = []
    for seed in SEEDS:
        X, y = friedman(seed)
        selector = GrootCV(
            objective="rmse",
            n_folds=3,
            n_iter=2,
            n_jobs=1,
            lgbm_params={"deterministic": True, "seed": seed},
            random_state=seed,
        ).fit(X, y)
        assert informative(selector.selected_features_) == {
            f"inf_{i}" for i in range(5)
        }
        kept.append(len(noise(selector.selected_features_)))
    assert np.mean(kept) <= 3


def test_grootcv_null_design_keeps_about_one_noise_column():
    kept = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(300, 10))).add_prefix("noise_")
        selector = GrootCV(
            objective="rmse",
            n_folds=5,
            n_iter=4,
            n_jobs=1,
            lgbm_params={"deterministic": True, "seed": seed},
            random_state=seed,
        ).fit(X, pd.Series(rng.normal(size=300)))
        kept.append(len(selector.selected_features_))
    # Exchangeable shadows keep 10 / 11 columns per run on average; shadows
    # redrawn in every fold average out, lower the cutoff and kept 2.5.
    assert np.mean(kept) <= 1.6


def test_lasso_selection_ignores_column_units_and_location():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        n = 400
        X = pd.DataFrame(
            rng.normal(size=(n, 5)),
            columns=["inf_a", "inf_b", "inf_c", "noise_d", "noise_e"],
        )
        X["noise_level"] = 50 + rng.normal(size=n)
        y = 1.0 + X.inf_a + 0.5 * X.inf_b + 0.25 * X.inf_c + rng.normal(size=n)
        base = LassoFeatureSelection(n_iterations=8, n_jobs=1).fit(X, y)
        assert {"inf_a", "inf_b"} <= set(base.selected_features_)
        assert "noise_level" not in base.selected_features_
        for column, change in [
            ("inf_c", lambda s: s * 1e-3),
            ("inf_a", lambda s: s + 50),
            ("noise_d", lambda s: s * 1e3),
            ("noise_level", lambda s: s - 50),
        ]:
            moved = X.assign(**{column: change(X[column])})
            model = LassoFeatureSelection(n_iterations=8, n_jobs=1).fit(moved, y)
            assert list(model.selected_features_) == list(base.selected_features_)


@pytest.mark.parametrize(
    "estimator,early_stopping_rounds",
    [
        # The estimator's own 100 trees; 6.0 forced 1000.
        (lgb.LGBMRegressor(verbose=-1), None),
        (lgb.LGBMRegressor(n_estimators=1000, verbose=-1), 20),
    ],
)
def test_leshy_recovers_friedman_signal(estimator, early_stopping_rounds):
    for seed in SEEDS:
        X, y = friedman(seed)
        selector = Leshy(
            estimator,
            early_stopping_rounds=early_stopping_rounds,
            max_iter=30,
            random_state=seed,
        ).fit(X, y)
        assert len(informative(selector.selected_features_)) == 5
        # perc=90 is lenient. Over 15 seeds, 1000 trees, the estimator's 100
        # and early stopping all kept 0 to 3 of the 15 noise columns, about one
        # on average; 4 leaves room for platform differences.
        assert len(noise(selector.selected_features_)) <= 4
