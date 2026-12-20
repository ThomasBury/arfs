"""Real caller regressions for the supported dependency APIs."""

import warnings
from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal, assert_series_equal
from rich.console import Console
from scipy.stats import f_oneway
from sklearn import config_context
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from arfs import association
from arfs import feature_selection as fs
from arfs.benchmark import sklearn_pimp_bench
from arfs.preprocessing import OrdinalEncoderPandas, PatsyTransformer


def test_public_lasso_selector_fits():
    x = np.arange(30.0)
    X = pd.DataFrame({"x": x})
    model = fs.LassoFeatureSelection(n_iterations=3).fit(X, x + np.sin(x))
    assert "x" in model.selected_features_
    assert np.isfinite(model.best_estimator_.coef_).all()
    assert np.isfinite(model.best_estimator_.predict(X)).all()


def test_summary_real_pipeline_renders_table(capsys):
    X = pd.DataFrame(
        {
            "missing": [np.nan] * 4,
            "constant": [1] * 4,
            "varying": [1, 2, 3, 4],
            "cat": pd.Categorical(["a", "b", "a", "b"]),
        }
    )
    pipe = Pipeline(
        [
            ("missing", fs.MissingValueThreshold(0.5)),
            ("unique", fs.UniqueValuesThreshold()),
            ("encoder", OrdinalEncoderPandas()),
            ("last", fs.UniqueValuesThreshold(10)),
        ]
    )
    assert pipe.fit_transform(X).shape == (4, 0)
    summary = fs.make_fs_summary(pipe)
    expected = pd.DataFrame(
        {
            "missing": [0, 1, 1, 1],
            "unique": [pd.NA, 0, 1, 1],
            "encoder": [pd.NA, pd.NA, 1, 1],
            "last": [pd.NA, pd.NA, 0, 0],
        },
        index=X.columns.rename("feature"),
        dtype="Int8",
    )
    assert_frame_equal(summary, expected)
    fs.print_fs_summary(summary)
    text = capsys.readouterr().out
    assert all(state in text for state in ["kept", "dropped", "absent"])


def test_summary_preserves_feature_names_through_an_array_step():
    X = pd.DataFrame({"a": [0, 1, 2], "b": [3, 5, 4], "c": [1, 1, 1]})
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("select", VarianceThreshold()),
            ("model", LinearRegression()),
        ]
    ).fit(X, X["a"])
    summary = fs.make_fs_summary(pipeline)
    assert pipeline[:-1].get_feature_names_out().tolist() == ["a", "b"]
    assert summary.index.tolist() == ["a", "b", "c"]
    assert summary["select"].tolist() == [1, 1, 0]


def test_summary_preserves_aliases_when_generated_names_collide():
    X = pd.DataFrame({"x1": [0.0, 1.0, 2.0], "x0": [1.0, 1.0, 1.0]})
    pipeline = Pipeline(
        [
            ("array", StandardScaler().set_output(transform="default")),
            ("frame", StandardScaler().set_output(transform="pandas")),
            ("select", VarianceThreshold().set_output(transform="pandas")),
        ]
    ).fit(X)

    assert pipeline.transform(X).columns.tolist() == ["x0"]
    assert fs.make_fs_summary(pipeline)["select"].to_dict() == {"x1": 1, "x0": 0}


def test_summary_recovers_aliases_after_output_context_exits():
    X = pd.DataFrame({"x1": [0.0, 1.0, 2.0], "x0": [1.0, 1.0, 1.0]})
    pipeline = Pipeline(
        [
            ("array", StandardScaler().set_output(transform="default")),
            ("frame", StandardScaler()),
            ("select", VarianceThreshold()),
        ]
    )
    with config_context(transform_output="pandas"):
        pipeline.fit(X)
        assert pipeline.transform(X).columns.tolist() == ["x0"]
        in_context = fs.make_fs_summary(pipeline)

    assert in_context["select"].to_dict() == {"x1": 1, "x0": 0}
    assert_frame_equal(fs.make_fs_summary(pipeline), in_context)


def test_summary_uses_feature_identity_after_mrmr_reorders_columns():
    # MRMR returns its selection in rank order. GrootCV used to reorder too, but
    # its output now follows input order.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({name: rng.normal(size=400) for name in ("z", "m", "a")})
    y = 3 * X.z + 2 * X.a + 1.5 * X.m + rng.normal(size=len(X)) * 0.1
    X.loc[:50, "a"] = np.nan
    pipeline = Pipeline(
        [
            (
                "mrmr",
                fs.MinRedundancyMaxRelevance(
                    n_features_to_select=3, n_jobs=1, show_progress=False
                ),
            ),
            ("missing", fs.MissingValueThreshold(0.05)),
        ]
    ).set_output(transform="default")
    pipeline.fit(X, y)

    selected = pipeline["mrmr"].transform(X).columns
    assert set(selected) == set(X.columns) and not selected.equals(X.columns)
    assert set(pipeline.transform(X).columns) == {"m", "z"}
    summary = fs.make_fs_summary(pipeline)
    assert summary["missing"].to_dict() == {"z": 1, "m": 1, "a": 0}


def test_summary_preserves_array_aliases_through_patsy_and_a_later_step():
    X = pd.DataFrame({"a": [0, 1, 2], "b": [3, 5, 4], "c": [1, 1, 1]})
    pipeline = Pipeline(
        [
            ("select", VarianceThreshold()),
            ("patsy", PatsyTransformer()),
            ("drop_intercept", VarianceThreshold()),
            ("model", LinearRegression()),
        ]
    ).fit(X, X["a"])

    assert pipeline[:2].get_feature_names_out().tolist() == ["Intercept", "a", "b"]
    summary = fs.make_fs_summary(pipeline)
    assert summary.index.tolist() == ["a", "b", "c", "Intercept"]
    assert summary.loc[["a", "b", "Intercept"], "patsy"].tolist() == [1, 1, 1]
    assert summary.loc[["a", "b", "Intercept"], "drop_intercept"].tolist() == [1, 1, 0]
    assert pd.isna(summary.loc["c", "patsy"])


def test_summary_skips_nested_pipeline_without_output_names():
    X = pd.DataFrame({"a": [0.0, 1, 2, 3], "b": [1.0] * 4, "c": [3.0, 1, 2, 0]})
    pipeline = Pipeline(
        [
            (
                "preprocess",
                make_pipeline(
                    FunctionTransformer(np.log1p), fs.MissingValueThreshold()
                ),
            ),
            ("select", fs.UniqueValuesThreshold()),
            ("model", LinearRegression()),
        ]
    ).fit(X, X["a"])

    expected = pd.DataFrame(
        {"select": [1, 0, 1]}, index=X.columns.rename("feature"), dtype="Int8"
    )
    assert_frame_equal(fs.make_fs_summary(pipeline), expected)


def test_summary_rejects_unfitted_pipeline_ending_with_stateless_step():
    pipeline = make_pipeline(fs.MissingValueThreshold(), FunctionTransformer())

    with pytest.raises(NotFittedError):
        fs.make_fs_summary(pipeline)


def test_summary_accepts_fitted_pipeline_with_custom_stateless_step():
    class Double(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return X * 2

    X = pd.DataFrame({"signal": [0, 1, 2], "constant": [1, 1, 1]})
    pipeline = Pipeline(
        [
            ("select", fs.UniqueValuesThreshold()),
            ("double", Double()),
            ("model", LinearRegression()),
        ]
    ).fit(X, X["signal"])

    expected = pd.DataFrame(
        {"select": [1, 0]}, index=X.columns.rename("feature"), dtype="Int8"
    )
    assert_frame_equal(fs.make_fs_summary(pipeline), expected)


def test_summary_omits_placeholder_rows_for_unnamed_model_input():
    X = pd.DataFrame({"a": [0, 1, 2], "b": [3, 5, 4], "c": [2, 1, 3], "d": [1, 1, 1]})
    pipeline = make_pipeline(
        fs.UniqueValuesThreshold(),
        StandardScaler(),
        FunctionTransformer(np.tanh),
        LinearRegression(),
    ).fit(X, X["a"])

    assert fs.make_fs_summary(pipeline).index.tolist() == X.columns.tolist()


@pytest.mark.parametrize("terminal", [False, True])
def test_summary_rendering_preserves_long_labels_in_narrow_console(terminal):
    features = [
        f"customer_account_balance_last_{months}_months" for months in (3, 6, 12)
    ]
    steps = [
        "missing",
        "unique",
        "cardinality",
        "collinearity",
        "encode",
        "lowimp",
        "leshy",
        "grootcv",
    ]
    summary = pd.DataFrame(
        {step: [1, 0, pd.NA] for step in steps},
        index=features,
        dtype="Int8",
    )
    buffer = StringIO()
    console = Console(file=buffer, width=80, force_terminal=terminal, color_system=None)
    fs.print_fs_summary(summary, console)

    output = buffer.getvalue()
    assert all(step in output for step in steps)
    lines = output.splitlines()
    for feature, state in zip(features, ("kept", "dropped", "absent"), strict=True):
        matches = [line for line in lines if feature in line]
        assert len(matches) == 1, buffer.getvalue()
        assert matches[0].count(state) == len(summary.columns)


def test_benchmark_real_permutation_plot():
    rng = np.random.default_rng(614)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["genuine", "other", "random"])
    y = 3 * X.genuine - X.other + rng.normal(size=200)
    fig = sklearn_pimp_bench(DecisionTreeRegressor(max_depth=2, random_state=8), X, y)
    try:
        fig.canvas.draw()
        assert sorted(t.get_text() for t in fig.axes[0].get_yticklabels()) == sorted(
            X.columns
        )
    finally:
        plt.close(fig)


def test_association_clustering_and_plot_preserve_data_and_owner():
    frame = pd.DataFrame(
        [[1.0, -0.8, 0.2], [-0.8, 1.0, 0.4], [0.2, 0.4, 1.0]],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    before = frame.copy()
    clustered = association.cluster_sq_matrix(frame)
    assert_frame_equal(clustered, before.loc[clustered.index, clustered.columns])
    assert sorted(clustered.columns) == sorted(frame.columns)
    fig, ax = plt.subplots(figsize=(5, 4))
    try:
        result, target_ax = association.plot_association_matrix(
            frame, ax=ax, show=False, annotate=True
        )
        assert result is fig and target_ax is ax
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert_allclose(ax.images[0].get_array(), before.loc[labels, labels])
        assert ax.images[0].get_clim() == (-1, 1)
        assert "-0.8" in [t.get_text().replace("−", "-") for t in ax.texts]
        fig.canvas.draw()
        assert_frame_equal(frame, before)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("weighted", [False, True])
def test_scalar_anova_preserves_reference_statistic_and_shape(weighted):
    groups = [np.array([1.0, 2.0, 4.0]), np.array([4.0, 5.0, 7.0])]
    weights = (
        [np.array([1, 2, 1]), np.array([2, 1, 3])]
        if weighted
        else [np.ones(3, dtype=int)] * 2
    )
    expected = f_oneway(*(np.repeat(g, w) for g, w in zip(groups, weights))).statistic
    actual = association.f_oneway_weighted(*zip(groups, weights))
    assert actual.shape == (1,)
    assert_allclose(actual[0], expected)


@pytest.mark.parametrize("different_levels", [False, True])
def test_scalar_anova_constant_handling(different_levels):
    groups = [np.full(3, 2.0), np.full(3, 4.0 if different_levels else 2.0)]
    with (
        warnings.catch_warnings(record=True) as caught,
        np.errstate(divide="ignore", invalid="ignore"),
    ):
        warnings.simplefilter("always", UserWarning)
        actual = association.f_oneway_weighted(*((g, np.ones(3)) for g in groups))
    assert actual.shape == (1,)
    assert np.isinf(actual[0]) if different_levels else np.isnan(actual[0])
    constant_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(constant_warnings) == (0 if different_levels else 1)
    if constant_warnings:
        assert str(constant_warnings[0].message) == "Features [0] are constant."


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_parallel_relevance_agrees(weighted, task):
    X = pd.DataFrame(
        {
            "number": [0.0, 1.0, 2.0, 3.0],
            "group": pd.Series(["a", "a", "b", "b"], dtype=object),
        }
    )
    w = np.array([1.0, 2.0, 1.0, 3.0]) if weighted else None
    y = pd.Series([1.0, 3.0, 2.0, 7.0], name="response")
    fn = association.f_cat_regression_parallel
    if task == "classification":
        y = pd.Series([0, 0, 1, 1], name="response")
        fn = association.f_cont_classification_parallel
    assert_series_equal(
        fn(X, y, sample_weight=w, n_jobs=1), fn(X, y, sample_weight=w, n_jobs=2)
    )
