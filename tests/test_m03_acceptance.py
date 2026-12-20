"""Frozen public acceptance tests for M03-A."""

from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from arfs.feature_selection import (
    BoostAGroota,
    CardinalityThreshold,
    CollinearityThreshold,
    GrootCV,
    LassoFeatureSelection,
    Leshy,
    MinRedundancyMaxRelevance,
    MissingValueThreshold,
    UniqueValuesThreshold,
    VariableImportance,
    make_fs_summary,
)


def _learner():
    return LGBMRegressor(n_estimators=25, n_jobs=1, random_state=0, verbose=-1)


def _grootcv():
    return GrootCV(
        objective="rmse",
        n_folds=3,
        n_iter=1,
        n_jobs=1,
        random_state=0,
        lgbm_params={"num_iterations": 80, "seed": 0, "min_data_in_leaf": 20},
    )


SELECTORS = {
    BoostAGroota: lambda: BoostAGroota(
        _learner(), iters=3, max_rounds=3, random_state=0
    ),
    CardinalityThreshold: lambda: CardinalityThreshold(threshold=30),
    CollinearityThreshold: lambda: CollinearityThreshold(threshold=0.8, n_jobs=1),
    GrootCV: _grootcv,
    LassoFeatureSelection: lambda: LassoFeatureSelection(n_iterations=5, n_jobs=1),
    Leshy: lambda: Leshy(_learner(), max_iter=20, random_state=0),
    MinRedundancyMaxRelevance: lambda: MinRedundancyMaxRelevance(
        n_features_to_select=2, n_jobs=1, show_progress=False, random_state=0
    ),
    MissingValueThreshold: lambda: MissingValueThreshold(threshold=0.2),
    UniqueValuesThreshold: lambda: UniqueValuesThreshold(threshold=1),
    VariableImportance: lambda: VariableImportance(
        threshold=0.9, lgb_kwargs={"num_threads": 1, "seed": 0, "num_iterations": 80}
    ),
}
LABELS = {"string": ["z", "b", "a", "m"], "integer": [3, 1, 2, 0]}
OUTPUT_CASES = [
    (labels, output) for labels in LABELS for output in ("default", "pandas")
]
# Add the Polars cases when the optional output dependency is installed.
if find_spec("polars") is not None:
    OUTPUT_CASES.append(("string", "polars"))


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    with threadpool_limits(limits=1):
        yield


def _signal_data(labels):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(144, 4))
    # Make the second column a stronger signal with much lower variance.
    target = 4 * values[:, 0] + 8 * values[:, 1] + 0.1 * rng.normal(size=len(values))
    values[:, 1] *= 0.1
    index = pd.Index(2 * np.arange(len(values)) + 1)
    return pd.DataFrame(values, index=index, columns=LABELS[labels]), pd.Series(
        target, index=index
    )


def _fit_selector(selector_class, labels, output="default"):
    X, y = _signal_data(labels)
    third_column = X.columns[2]
    if selector_class is CardinalityThreshold:
        X[third_column] = [f"id{i}" for i in range(len(X))]
    elif selector_class is CollinearityThreshold:
        X[third_column] = X.iloc[:, 0]
    elif selector_class is MissingValueThreshold:
        X[third_column] = np.nan
    elif selector_class is UniqueValuesThreshold:
        X[third_column] = 5.0
    selector = SELECTORS[selector_class]()
    if output != "default":
        selector.set_output(transform=output)
    return selector.fit(X, y), X


def _assert_output_type(transformed, output):
    if output == "polars":
        import polars as pl

        assert isinstance(transformed, pl.DataFrame)
    else:
        assert isinstance(transformed, pd.DataFrame)


@pytest.mark.parametrize("selector_class", SELECTORS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("labels", LABELS)
def test_support_selected_features_and_names(selector_class, labels):
    """A1 and A2. Preserve support and the distinct GrootCV and MRMR orders."""
    selector, X = _fit_selector(selector_class, labels)
    selected = list(selector.selected_features_)
    if selector_class is LassoFeatureSelection:
        support = np.asarray(selector.support_)
    else:
        support = np.asarray(selector.get_support())
    np.testing.assert_array_equal(support, X.columns.isin(selected), strict=True)
    assert 0 < len(selected) < X.shape[1]
    supported_names = list(X.columns[support])
    names = list(selector.get_feature_names_out())

    if selector_class is GrootCV:
        assert selected == [X.columns[1], X.columns[0]]
        assert names == supported_names
    elif selector_class is MinRedundancyMaxRelevance:
        assert selected == [X.columns[1], X.columns[0]]
        assert names == selected
    else:
        assert names == selected == supported_names


@pytest.mark.parametrize("selector_class", SELECTORS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize(("labels", "output"), OUTPUT_CASES)
def test_transform_returns_named_input_columns(selector_class, labels, output):
    """A1 and A2. Each output column carries its named input column's values."""
    selector, X = _fit_selector(selector_class, labels, output)
    transformed = selector.transform(X)
    _assert_output_type(transformed, output)
    names = list(selector.get_feature_names_out())
    assert list(transformed.columns) == names
    if output != "polars":
        assert transformed.index.equals(X.index)
    np.testing.assert_array_equal(transformed.to_numpy(), X.loc[:, names].to_numpy())


@pytest.mark.parametrize(
    "selector_class",
    [cls for cls in SELECTORS if cls is not LassoFeatureSelection],
    ids=lambda cls: cls.__name__,
)
@pytest.mark.parametrize(("labels", "output"), OUTPUT_CASES)
def test_inverse_transform_restores_input_positions(selector_class, labels, output):
    """A1. Restore selected values to fitted positions and fill gaps with zeros."""
    selector, X = _fit_selector(selector_class, labels, output)
    support = np.asarray(selector.get_support())
    expected = np.zeros(X.shape)
    expected[:, support] = X.iloc[:, support].to_numpy()
    np.testing.assert_array_equal(
        selector.inverse_transform(selector.transform(X)), expected
    )


def test_summary_marks_the_integer_column_dropped_by_variance_threshold():
    """A3. Attribute the variance drop to the same label as the actual drop."""
    X, y = _signal_data("integer")
    pipeline = Pipeline(
        [("groot", _grootcv()), ("variance", VarianceThreshold(threshold=0.05))]
    ).fit(X, y)

    before_variance = pipeline["groot"].transform(X)
    variance_support = pipeline["variance"].get_support()
    assert list(before_variance.columns[~variance_support]) == [1]
    assert list(before_variance.columns[variance_support]) == [3]
    summary = make_fs_summary(pipeline)
    assert summary.loc[1, "variance"] == 0
    assert summary.loc[3, "variance"] == 1
    assert summary.loc[[2, 0], "variance"].isna().all()


@pytest.mark.parametrize(("labels", "output"), OUTPUT_CASES)
def test_grootcv_empty_selection_has_no_columns_or_names(labels, output):
    """A4. An empty selection has zero output columns and empty names."""
    X, _ = _signal_data(labels)
    selector = _grootcv()
    if output != "default":
        selector.set_output(transform=output)
    selector.fit(X, np.zeros(len(X)))

    np.testing.assert_array_equal(
        selector.get_support(), np.zeros(X.shape[1], dtype=bool)
    )
    assert list(selector.selected_features_) == []
    assert list(selector.get_feature_names_out()) == []
    transformed = selector.transform(X)
    _assert_output_type(transformed, output)
    assert list(transformed.columns) == []
    if output != "polars":
        assert transformed.index.equals(X.index)


def test_grootcv_empty_inverse_transform_rejects_dense_input():
    """A4. Preserve ValueError for dense zero-column input."""
    X, _ = _signal_data("integer")
    selector = _grootcv().fit(X, np.zeros(len(X)))
    assert not selector.get_support().any()
    with pytest.raises(ValueError):
        selector.inverse_transform(np.empty((len(X), 0)))


def test_grootcv_repeated_fits_reproduce_support_evidence_and_output():
    """M03 boundary invariant. An integer seed replays a one-thread fit."""
    X, y = _signal_data("integer")
    first = _grootcv().fit(X, y)
    second = _grootcv().fit(X, y)
    np.testing.assert_array_equal(first.get_support(), second.get_support())
    pd.testing.assert_frame_equal(first.evidence_, second.evidence_, check_exact=True)
    pd.testing.assert_frame_equal(
        first.transform(X), second.transform(X), check_exact=True
    )
