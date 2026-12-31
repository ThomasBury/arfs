"""Column labels and inverse placement shared by the feature selectors."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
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
    StepwiseFeatureSelection,
    UniqueValuesThreshold,
    VariableImportance,
)
from arfs.preprocessing import (
    IntervalToMidpoint,
    OrdinalEncoderPandas,
    TreeDiscretizer,
    TreeGrouper,
)


def _learner():
    return LGBMRegressor(n_estimators=25, n_jobs=1, random_state=0, verbose=-1)


SELECTORS = {
    BoostAGroota: lambda: BoostAGroota(
        _learner(), iters=3, max_rounds=3, random_state=0
    ),
    CardinalityThreshold: lambda: CardinalityThreshold(threshold=30),
    CollinearityThreshold: lambda: CollinearityThreshold(threshold=0.8, n_jobs=1),
    GrootCV: lambda: GrootCV(
        objective="rmse",
        n_folds=3,
        n_iter=1,
        n_jobs=1,
        random_state=0,
        lgbm_params={"num_iterations": 80, "seed": 0, "min_data_in_leaf": 20},
    ),
    LassoFeatureSelection: lambda: LassoFeatureSelection(n_iterations=5, n_jobs=1),
    Leshy: lambda: Leshy(_learner(), max_iter=20, random_state=0),
    MinRedundancyMaxRelevance: lambda: MinRedundancyMaxRelevance(
        n_features_to_select=2, n_jobs=1, show_progress=False, random_state=0
    ),
    MissingValueThreshold: lambda: MissingValueThreshold(threshold=0.2),
    StepwiseFeatureSelection: StepwiseFeatureSelection,
    UniqueValuesThreshold: lambda: UniqueValuesThreshold(threshold=1),
    VariableImportance: lambda: VariableImportance(
        threshold=0.9, lgb_kwargs={"num_threads": 1, "seed": 0, "num_iterations": 80}
    ),
}
# Distinct integers that a float conversion merges: 2**53 + 1 becomes 2**53.
# A missing label makes a nullable index convert its labels to floats.
NULLABLE = {
    "complete": pd.Index([2**53 + 1, 2**53, 2**53 + 3, 7], dtype="Int64"),
    "missing": pd.Index([2**53 + 1, 2**53, 2**53 + 3, pd.NA], dtype="Int64"),
}
# Index.equals matches None with NaN, so it misses a swap of the two.
NONE_AND_NAN = pd.Index([None, np.nan, 2**53 + 3, 7], dtype=object)


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    with threadpool_limits(limits=1):
        yield


def _name(estimator):
    return getattr(estimator, "__name__", type(estimator).__name__)


def _data(selector_class, labels):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(144, 4))
    y = 4 * values[:, 0] + 8 * values[:, 1] + 0.1 * rng.normal(size=len(values))
    values[:, 1] *= 0.1
    X = pd.DataFrame(values, columns=labels)
    # Give each threshold selector one column to drop.
    third = X.columns[2]
    if selector_class is CardinalityThreshold:
        X[third] = [f"id{i}" for i in range(len(X))]
    elif selector_class is CollinearityThreshold:
        X[third] = X.iloc[:, 0]
    elif selector_class is MissingValueThreshold:
        X[third] = np.nan
    elif selector_class is UniqueValuesThreshold:
        X[third] = 5.0
    return X, pd.Series(y)


def _labels(labels):
    # Missing labels cannot be compared with ==, so compare object indexes.
    return pd.Index(labels, dtype=object)


def _positions(X, names):
    positions = _labels(X.columns).get_indexer(_labels(names))
    assert (positions >= 0).all()
    return positions


@pytest.mark.parametrize("output", ["default", "pandas"])
@pytest.mark.parametrize("labels", NULLABLE)
@pytest.mark.parametrize("selector_class", SELECTORS, ids=_name)
def test_nullable_integer_labels_stay_exact(selector_class, labels, output):
    X, y = _data(selector_class, NULLABLE[labels])
    selector = SELECTORS[selector_class]()
    if output == "pandas":
        selector.set_output(transform="pandas")
    selector.fit(X, y)
    names = _labels(selector.get_feature_names_out())
    transformed = selector.transform(X)

    assert len(names) and names.is_unique
    assert _labels(transformed.columns).equals(names)
    np.testing.assert_array_equal(
        transformed.to_numpy(dtype=float),
        X.iloc[:, _positions(X, names)].to_numpy(dtype=float),
    )
    assert _labels(selector.get_feature_names_out(X.columns)).equals(names)
    # 2**53 + 1 and 2**53 share a float, so only exact labels tell them apart.
    with pytest.raises(ValueError, match="input_features"):
        selector.get_feature_names_out(X.columns[[1, 0, 2, 3]])


# pandas 3 infers a string dtype for a list of strings and a missing label,
# which turns the missing label into NaN, and these selectors look columns up
# by list. pandas 2 keeps such a list as objects.
_STRING_LIST_LOOKUP = pytest.mark.xfail(
    pd.Index(["a", None]).dtype != object,
    raises=(KeyError, ValueError),
    strict=True,
    reason="list lookup of the labels under pandas string inference",
)


@pytest.mark.parametrize("missing", [None, pd.NA], ids=repr)
@pytest.mark.parametrize(
    "selector_class",
    [
        pytest.param(cls, marks=_STRING_LIST_LOOKUP)
        if cls
        in (
            GrootCV,
            LassoFeatureSelection,
            MinRedundancyMaxRelevance,
            MissingValueThreshold,
        )
        else cls
        for cls in SELECTORS
    ],
    ids=_name,
)
def test_missing_string_labels_select_their_columns(selector_class, missing):
    X, y = _data(selector_class, pd.Index(["z", "b", "a", missing], dtype=object))
    selector = SELECTORS[selector_class]().fit(X, y)
    names = _labels(selector.get_feature_names_out())
    transformed = selector.transform(X)

    assert len(names) and _labels(transformed.columns).equals(names)
    np.testing.assert_array_equal(
        transformed.to_numpy(dtype=float),
        X.iloc[:, _positions(X, names)].to_numpy(dtype=float),
    )
    assert _labels(selector.get_feature_names_out(X.columns)).equals(names)


@pytest.mark.parametrize("labels", NULLABLE)
def test_grootcv_groups_keep_nullable_integer_labels_exact(labels):
    X, y = _data(GrootCV, NULLABLE[labels])
    selector = SELECTORS[GrootCV]().set_params(groups={"pair": X.columns[:2]})
    selector.fit(X, y)
    support = selector.get_support()

    # The signal pair holds 2**53 + 1 and 2**53, which a float conversion merges.
    assert support[:2].all()
    assert _labels(selector.get_feature_names_out()).equals(_labels(X.columns[support]))
    pd.testing.assert_frame_equal(selector.transform(X), X.loc[:, support])


def test_grootcv_groups_keep_exact_labels_of_older_fits():
    X, y = _data(GrootCV, NULLABLE["missing"])
    selector = SELECTORS[GrootCV]().set_params(groups={"pair": X.columns[:2]})
    selector.fit(X, y)
    # Fits before exact labels stored the rounded float labels.
    selector.feature_names_in_ = X.columns.to_numpy()

    pd.testing.assert_frame_equal(
        selector.transform(X), X.loc[:, selector.get_support()]
    )


_NONE_AND_NAN_FIT = pytest.mark.xfail(
    reason="Fitting with both None and NaN labels fails, as before this change.",
    raises=(IndexError, ValueError),
    strict=True,
)


@pytest.mark.parametrize(
    "selector_class",
    [
        pytest.param(cls, marks=_NONE_AND_NAN_FIT)
        if cls
        in {
            BoostAGroota,
            GrootCV,
            MinRedundancyMaxRelevance,
            MissingValueThreshold,
        }
        else cls
        for cls in SELECTORS
    ],
    ids=_name,
)
def test_feature_names_tell_none_from_nan(selector_class):
    X, y = _data(selector_class, NONE_AND_NAN)
    selector = SELECTORS[selector_class]().fit(X, y)
    names = selector.get_feature_names_out()

    assert _labels(selector.get_feature_names_out(X.columns)).equals(_labels(names))
    with pytest.raises(ValueError, match="input_features"):
        selector.get_feature_names_out(X.columns[[1, 0, 2, 3]])


def test_collinearity_can_drop_the_column_with_a_missing_label():
    X, y = _data(None, NULLABLE["missing"])
    X[X.columns[3]] = X.iloc[:, 0]
    selector = CollinearityThreshold(threshold=0.8, n_jobs=1).fit(X, y)

    assert selector.get_support().sum() == 3
    pd.testing.assert_frame_equal(
        selector.transform(X), X.loc[:, selector.get_support()]
    )


@pytest.mark.parametrize("labels", [*NULLABLE, "none and nan"])
@pytest.mark.parametrize(
    "transformer",
    [
        OrdinalEncoderPandas(),
        TreeDiscretizer(n_bins=3),
        TreeGrouper(),
        IntervalToMidpoint(),
    ],
    ids=_name,
)
def test_transformers_check_their_fitted_labels_exactly(transformer, labels):
    X, y = _data(None, NULLABLE.get(labels, NONE_AND_NAN))
    # Configured output makes IntervalToMidpoint check the input columns too.
    transformer = clone(transformer).set_output(transform="pandas").fit(X, y)
    swapped = X.iloc[:, [1, 0, 2, 3]]

    assert _labels(transformer.transform(X).columns).equals(_labels(X.columns))
    assert _labels(transformer.get_feature_names_out(X.columns)).equals(
        _labels(X.columns)
    )
    # The swapped pair shares a float, or is None and NaN, which equals merges.
    with pytest.raises(ValueError, match="must match"):
        transformer.transform(swapped)
    with pytest.raises(ValueError, match="input_features"):
        transformer.get_feature_names_out(swapped.columns)


def test_pipeline_passes_a_missing_label_between_steps():
    X, y = _data(None, NULLABLE["missing"])
    pipe = make_pipeline(
        SELECTORS[UniqueValuesThreshold](), TreeDiscretizer(n_bins=3)
    ).fit(X, y)

    # Each step checks the names the previous step reports.
    assert _labels(pipe.get_feature_names_out()).equals(_labels(X.columns))


@pytest.mark.parametrize(
    "selector_class",
    [cls for cls in SELECTORS if cls is not LassoFeatureSelection],
    ids=_name,
)
def test_inverse_transform_keeps_missing_and_infinite_values(selector_class):
    X, y = _data(selector_class, ["z", "b", "a", "m"])
    selector = SELECTORS[selector_class]().fit(X, y)
    names = selector.get_feature_names_out()
    selected = selector.transform(X).to_numpy(dtype=float, copy=True)
    selected[0] = np.nan
    selected[1, 0] = np.inf

    restored = selector.inverse_transform(selected)

    expected = np.zeros(X.shape)
    expected[:, _positions(X, names)] = selected
    np.testing.assert_array_equal(restored, expected)
