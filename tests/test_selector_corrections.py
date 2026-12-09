"""Shadows, GrootCV labels and parameters, the standardized lasso, tags and labels."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal
from sklearn.base import is_regressor
from sklearn.utils import get_tags

from arfs import association as assoc
from arfs.feature_selection import (
    CardinalityThreshold,
    CollinearityThreshold,
    MinRedundancyMaxRelevance,
    MissingValueThreshold,
    UniqueValuesThreshold,
    VariableImportance,
    lasso,
)
from arfs.feature_selection import allrelevant as ar

FAST = {"num_iterations": 10, "min_data_in_leaf": 5, "seed": 1, "deterministic": True}


def binary_data(n=120):
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    y = pd.Series((X.a + 0.5 * rng.normal(size=n) > 0).astype(int))
    return X, y


def regression_data(n=120):
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    return X, pd.Series(2 * X.a + X.b + rng.normal(size=n))


# Shadows ---------------------------------------------------------------------------


def test_boostagroota_keeps_round_shadows_and_draws_fresh_splits(monkeypatch):
    X, y = regression_data()
    frames, seeds = [], []

    def importance(estimator, X, y, sample_weight=None, cat_feature=None, **kwargs):
        frames.append(X.copy())
        seeds.append(kwargs["random_state"])
        n = X.shape[1] // 2
        # Two real features beat every shadow, the others do not.
        return np.r_[np.ones(2), np.zeros(n - 2), np.full(n, 0.5)]

    monkeypatch.setattr(ar, "_get_imp", importance)
    selector = ar.BoostAGroota(
        lgb.LGBMRegressor(verbosity=-1),
        iters=3,
        max_rounds=5,
        importance="native",
        random_state=7,
    )
    with pytest.warns(UserWarning, match="native"):
        selector.fit(X, y)
    assert selector.n_rounds_ == 2
    assert selector.selected_features_.tolist() == ["a", "b"]
    for start in (0, 3):
        for frame in frames[start + 1 : start + 3]:
            assert_frame_equal(frame, frames[start])
    assert len(set(seeds)) == len(seeds) == 6
    first = seeds.copy()
    seeds.clear()
    with pytest.warns(UserWarning, match="native"):
        selector.fit(X, y)
    assert seeds == first


def test_boostagroota_default_cutoff_is_the_maximum_shadow():
    assert ar.BoostAGroota().cutoff == 1


def test_groot_draws_one_shadow_per_fit(monkeypatch):
    X, y = regression_data()
    sizes = []
    create_shadow = ar._create_shadow

    def shadow(frame, *args, **kwargs):
        sizes.append(len(frame))
        return create_shadow(frame, *args, **kwargs)

    monkeypatch.setattr(ar, "_create_shadow", shadow)
    selector = ar.GrootCV(
        objective="l2", n_folds=3, n_iter=2, n_jobs=1, lgbm_params=FAST
    ).fit(X, y)
    assert sizes == [len(X)]
    assert selector.cv_df.filter(like="fscore").shape[1] == 6
    assert selector.n_features_in_ == X.shape[1]


# GrootCV labels and parameters -------------------------------------------------------


@pytest.mark.parametrize("labels", [("a", "b"), (1, 2), (3, 7), (True, False)])
def test_groot_binary_labels_are_mapped_to_codes(labels):
    X, y = binary_data()
    relabeled = pd.Series(np.where(y == 1, labels[1], labels[0]))
    params = {
        "objective": "binary",
        "n_folds": 2,
        "n_iter": 1,
        "n_jobs": 1,
        "lgbm_params": FAST,
    }
    reference = ar.GrootCV(**params).fit(X, y)
    selector = ar.GrootCV(**params).fit(X, relabeled)
    importance = selector.cv_df.filter(like="fscore")
    # LightGBM's binary objective treats any label > 0 as positive.
    assert importance.to_numpy().sum() > 0
    if labels[0] < labels[1]:
        assert_frame_equal(selector.cv_df, reference.cv_df)


def test_groot_metric_name_objective_resolves_to_binary():
    X, y = binary_data()
    params = {"n_folds": 2, "n_iter": 1, "n_jobs": 1, "lgbm_params": FAST}
    named = ar.GrootCV(objective="binary_logloss", **params).fit(X, y)
    binary = ar.GrootCV(objective="binary", **params).fit(X, y)
    assert_frame_equal(named.cv_df, binary.cv_df)


@pytest.mark.parametrize(
    "params,weighted",
    [
        ({"scale_pos_weight": 3.0}, False),
        ({"is_unbalance": False}, False),
        ({"unbalance": False}, False),
        ({}, True),
    ],
)
def test_groot_automatic_balance_defers_to_user_weighting(params, weighted):
    X = pd.DataFrame({"a": np.arange(10)})
    y = pd.Series(["no"] * 9 + ["yes"])
    assert ar._set_lgb_parameters(X, y, "binary", False, True, 1)["is_unbalance"]
    resolved = ar._set_lgb_parameters(
        X, y, "binary", False, True, 1, lgbm_params=params, weighted=weighted
    )
    assert resolved.get("is_unbalance") == params.get("is_unbalance")


def test_groot_user_scale_pos_weight_trains_on_imbalanced_target():
    X, y = binary_data(200)
    y[:] = 0
    y.iloc[::10] = 1
    selector = ar.GrootCV(
        objective="binary",
        n_folds=2,
        n_iter=1,
        n_jobs=1,
        lgbm_params={**FAST, "scale_pos_weight": 3.0},
    ).fit(X, y)
    assert np.isfinite(selector.sha_cutoff)


@pytest.mark.parametrize(
    "name,value",
    [
        ("cutoff", 0),
        ("cutoff", np.inf),
        ("n_iter", 0),
        ("n_folds", 1.5),
        ("n_folds", 1),
        ("n_iter", True),
    ],
)
def test_groot_validates_parameters_at_fit(name, value):
    X, y = regression_data()
    selector = ar.GrootCV(objective="l2", **{name: value})
    with pytest.raises(ValueError, match=name):
        selector.fit(X, y)
    with pytest.raises(ValueError, match=name):
        ar.GrootCV(objective="l2").set_params(**{name: value}).fit(X, y)


# Lasso -------------------------------------------------------------------------------


def glm_data():
    rng = np.random.default_rng(31)
    X = pd.DataFrame(rng.normal(size=(150, 3)), columns=["a", "b", "c"])
    w = rng.uniform(0.2, 2, len(X))
    y = 2 + 3 * X.a.to_numpy() + rng.normal(size=len(X))
    return X, y, w


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_refit_matches_statsmodels_refit_on_identical_support(family):
    X, y, w = glm_data()
    if family == "poisson":
        y = np.random.default_rng(2).poisson(np.exp(0.3 + 0.5 * X.a.to_numpy()))
    model = lasso.EnetGLM(family=family, alpha=0.0, L1_wt=1).fit(X, y, w)
    reference = sm.GLM(
        y,
        sm.add_constant(X),
        var_weights=w,
        family=lasso._map_family_link(family),
    ).fit_regularized(alpha=1e-9, L1_wt=1, refit=True)
    assert (np.asarray(reference.params) != 0).all()
    for name in ["params", "bse", "llf", "scale", "deviance", "pearson_chi2"]:
        assert_allclose(
            getattr(model.result, name), getattr(reference, name), rtol=1e-7
        )
    for name in ["df_model", "df_resid"]:
        assert getattr(model.result, name) == getattr(reference, name)
    assert_allclose(model.model.mu, reference.model.mu, rtol=1e-7)
    assert_allclose(model.model.scale, reference.model.scale, rtol=1e-7)
    assert model.result.regularized and model.result.method == "elastic_net"
    assert "No. Iterations" in str(model.summary())


def test_intercept_is_not_penalized():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    y = 100 + rng.normal(size=200)
    model = lasso.EnetGLM(alpha=1e3, L1_wt=1).fit(X, y)
    assert_allclose(model.coef_, [y.mean(), 0, 0])
    assert_allclose(model.predict(X), y.mean())


@pytest.mark.parametrize(
    "change", [lambda s: s + 50, lambda s: s * 1e3, lambda s: s * 1e-3]
)
def test_selection_ignores_column_location_and_units(change):
    X, y, w = glm_data()
    base = np.asarray(lasso.EnetGLM(alpha=0.2, L1_wt=1).fit(X, y, w).coef_) != 0
    assert base.any() and not base.all()
    for column in X.columns:
        moved = X.copy()
        moved[column] = change(moved[column])
        model = lasso.EnetGLM(alpha=0.2, L1_wt=1).fit(moved, y, w)
        assert_array_equal(np.asarray(model.coef_) != 0, base)


@pytest.mark.parametrize("factor", [1e3, 1e-3])
def test_selection_without_intercept_ignores_column_units(factor):
    # Without an intercept columns are only scaled, so units still do not matter;
    # location does, as the model has no intercept to absorb it.
    X, y, w = glm_data()
    y = y - 2
    base = lasso.EnetGLM(alpha=0.2, L1_wt=1, fit_intercept=False).fit(X, y, w)
    base = np.asarray(base.coef_) != 0
    assert base.any() and not base.all()
    for column in X.columns:
        moved = X.copy()
        moved[column] = moved[column] * factor
        model = lasso.EnetGLM(alpha=0.2, L1_wt=1, fit_intercept=False).fit(moved, y, w)
        assert_array_equal(np.asarray(model.coef_) != 0, base)


def test_alpha_vector_and_sign_are_validated():
    X, y, w = glm_data()
    with pytest.raises(ValueError, match="one value per design column"):
        lasso.EnetGLM(alpha=[0.1, 0.1]).fit(X, y, w)
    with pytest.raises(ValueError, match="nonnegative"):
        lasso.EnetGLM(alpha=-1.0).fit(X, y, w)
    model = lasso.EnetGLM(alpha=[0, 100, 0, 0], L1_wt=1).fit(X, y, w)
    assert_array_equal(np.asarray(model.coef_) != 0, [True, False, True, True])


def test_zero_alpha_keeps_all_zero_column_at_zero():
    X, y, w = glm_data()
    X["zero"] = 0.0
    model = lasso.EnetGLM(alpha=0.0, L1_wt=1).fit(X, y, w)
    assert np.isfinite(model.coef_).all()
    assert model.coef_[-1] == 0


def test_selector_never_outputs_the_generated_intercept():
    X, y, w = glm_data()
    selector = lasso.LassoFeatureSelection(n_iterations=4, n_jobs=1).fit(X, y, w)
    assert selector.best_estimator_.added_intercept_ == "Intercept"
    assert selector.design_support_[0]
    assert "Intercept" not in selector.selected_features_
    assert (
        selector.transform(X).columns.tolist() == selector.selected_features_.tolist()
    )


def test_estimator_kinds_follow_scikit_learn_tags():
    assert is_regressor(lasso.EnetGLM())
    assert lasso.LassoFeatureSelection().__sklearn_tags__().transformer_tags is not None


# Tags and labels ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator,supervised",
    [
        (MissingValueThreshold(), False),
        (UniqueValuesThreshold(), False),
        (CardinalityThreshold(), False),
        (CollinearityThreshold(), False),
        (VariableImportance(), False),
        (ar.Leshy(lgb.LGBMRegressor(verbosity=-1)), True),
        (ar.BoostAGroota(), True),
        (ar.GrootCV(), True),
        (MinRedundancyMaxRelevance(n_features_to_select=1), True),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, bool) else "",
)
def test_selectors_declare_missing_value_support(estimator, supervised):
    tags = get_tags(estimator)
    assert tags.input_tags.allow_nan
    if supervised:
        assert tags.target_tags.required


def test_association_series_rejects_a_bare_label():
    X = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 3.0, 2.0, 4.0], "ab": [0.0, 1.0, 1.0, 0.0]}
    )
    # A string is not a list of labels, even when its characters are labels.
    with pytest.raises(TypeError, match="list-like"):
        assoc.association_series(X, target="ab", features="ab")


@pytest.mark.parametrize("features", [["b", "a"], ["b", "b"]])
def test_association_series_rejects_repeated_or_target_features(features):
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 3.0, 2.0, 4.0]})
    with pytest.raises(ValueError, match="distinct labels other than the target"):
        assoc.association_series(X, target="a", features=features)


def test_association_functions_reject_duplicate_column_labels():
    X = pd.DataFrame(np.arange(12.0).reshape(4, 3), columns=["a", "b", "a"])
    with pytest.raises(ValueError, match="unique column labels"):
        assoc.f_cont_regression_parallel(X, pd.Series([1.0, 3.0, 2.0, 4.0]))
    with pytest.raises(ValueError, match="unique column labels"):
        assoc.association_series(X, target="b")


def test_column_labelled_zero_keeps_its_associations():
    rng = np.random.default_rng(0)
    nominal = list("aabbc") * 6
    X = pd.DataFrame({0: nominal, 1: nominal, 2: rng.normal(size=30)})
    named = X.set_axis(["c0", "c1", "c2"], axis=1)
    kept = CollinearityThreshold(threshold=0.9, n_jobs=1).fit(X).selected_features_
    expected = CollinearityThreshold(threshold=0.9, n_jobs=1).fit(named)
    assert [f"c{c}" for c in kept] == list(expected.selected_features_)
    pair = assoc.cramer_v(
        pd.Series(nominal, name=0), pd.Series(nominal[::-1], name=""), as_frame=True
    )
    assert set(pair.row) == {0, ""}
    series = assoc.association_series(X, target=0, features=[1], n_jobs=1)
    assert series[1] == pytest.approx(1.0)


def test_groot_unused_target_categories_are_not_classes():
    X = pd.DataFrame({"a": np.arange(20)})
    y = pd.Series(pd.Categorical([0, 1] * 10, categories=[0, 1, 2]))
    params = ar._set_lgb_parameters(X, y, "binary", False, True, 1)
    assert params["objective"] == "binary"
    assert "num_class" not in params
