"""Shadow selectors keep feature names and values together in DataFrame output."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.ensemble import RandomForestRegressor

from arfs.feature_selection import GrootCV, Leshy
from arfs.feature_selection._shadow import (
    draw_shadow_groups,
    resolve_groups,
    select_columns,
)


@pytest.mark.parametrize("local_config", [False, True])
def test_pandas_output_preserves_values_when_selection_order_differs(local_config):
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(240, 2)), columns=["z", "a"])
    y = X.z + X.a
    selector = GrootCV(
        objective="l2",
        n_folds=2,
        n_iter=1,
        n_jobs=1,
        cutoff=1e6,
        lgbm_params={"num_iterations": 12, "min_data_in_leaf": 5},
        random_state=7,
    ).fit(X, y)

    assert selector.selected_features_.tolist() == ["a", "z"]
    assert selector.get_feature_names_out().tolist() == ["z", "a"]
    pd.testing.assert_frame_equal(selector.transform(X), X)
    if local_config:
        result = selector.set_output(transform="pandas").transform(X)
    else:
        with config_context(transform_output="pandas"):
            result = selector.transform(X)
            pd.testing.assert_frame_equal(
                selector.set_output(transform="default").transform(X), X
            )
    pd.testing.assert_frame_equal(result, X)


@pytest.mark.parametrize(
    "columns", [[None, "a"], [pd.NA, "a"], [np.nan, "a"], [True, False]]
)
@pytest.mark.parametrize("mode", ["leshy", "grootcv"])
def test_group_support_and_transform_use_fitted_column_labels(columns, mode):
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(240, 2)), columns=pd.Index(columns, dtype=object))
    groups = {"both": columns}
    if mode == "leshy":
        selector = Leshy(
            lgb.LGBMRegressor(n_estimators=12, n_jobs=1, verbosity=-1),
            random_state=7,
            groups=groups,
        )
    else:
        selector = GrootCV(
            objective="l2",
            n_folds=2,
            n_iter=1,
            n_jobs=1,
            cutoff=1e6,
            lgbm_params={"num_iterations": 12, "min_data_in_leaf": 5},
            random_state=7,
            groups=groups,
        )
    selector.fit(X, X.sum(axis=1))

    assert selector.evidence_["decision"].tolist() == ["confirmed"]
    np.testing.assert_array_equal(selector.get_support(), [True, True])
    pd.testing.assert_index_equal(
        pd.Index(selector.selected_features_, dtype=object), X.columns
    )
    pd.testing.assert_frame_equal(selector.transform(X), X)
    pd.testing.assert_frame_equal(selector.transform(X.iloc[:2, ::-1]), X.iloc[:2])
    with pytest.raises(KeyError):
        selector.transform(X.iloc[:, :1])


def test_group_members_require_exact_interval_labels():
    columns = pd.IntervalIndex.from_breaks([0, 1, 2])
    with pytest.raises(ValueError, match="absent from the fitted input"):
        resolve_groups(columns, {"pair": [0.5, columns[1]]})
    assert resolve_groups(columns, {"pair": list(columns)}) == {"pair": (0, 1)}


def test_group_members_accept_index_and_one_dimensional_array():
    columns = pd.Index(["a", "b", "c"])
    pair = columns[[2, 0]]
    for members in (pair, pair.to_numpy()):
        assert resolve_groups(columns, {"pair": members}) == {
            "pair": (0, 2),
            "b": (1,),
        }
    for invalid in (np.array("a"), np.array([["a", "c"]]), pair[:0]):
        with pytest.raises(ValueError, match="nonempty one-dimensional sequence"):
            resolve_groups(columns, {"pair": invalid})


def test_shadow_groups_double_within_each_width_after_one_copy_of_every_group():
    pairs = [(2 * i, 2 * i + 1) for i in range(5)]
    groups = [(10,), *pairs, (11,), (12, 13, 14)]
    shadows, draws = draw_shadow_groups(groups)
    # One copy per group comes first, so widths with five need no other draw.
    assert shadows[: len(groups)] == groups
    assert draws[2] == [1, 2, 3, 4, 5]
    assert {width: len(units) for width, units in draws.items()} == {1: 8, 2: 5, 3: 8}
    for width, units in draws.items():
        assert {len(shadows[unit]) for unit in units} == {width}
    assert sorted(unit for units in draws.values() for unit in units) == list(
        range(len(shadows))
    )
    assert [shadows[unit] for unit in draws[1]] == [(10,), (11,)] * 4


def test_grootcv_trains_on_shadow_columns_in_the_documented_order(monkeypatch):
    trained = []
    train = lgb.train

    def record(params, train_set, *args, **kwargs):
        trained.append(np.asarray(train_set.data))
        return train(params, train_set, *args, **kwargs)

    monkeypatch.setattr(lgb, "train", record)
    # Disjoint value ranges identify the source of each shadow column.
    X = pd.DataFrame(
        np.random.default_rng(7).random((80, 4)) + 10 * np.arange(4),
        columns=["a", "b", "c", "d"],
    )
    GrootCV(
        objective="l2",
        n_folds=2,
        n_iter=1,
        n_jobs=1,
        lgbm_params={"num_iterations": 2},
        groups={"pair": ["d", "b"]},
    ).fit(X, X["a"])
    sources = trained[0].mean(axis=0) // 10
    first = [0, 1, 3, 2]
    assert sources.tolist() == [0, 1, 2, 3, *first, *[0, 2] * 3, *[1, 3] * 7]


@pytest.mark.parametrize("groups", [None, {}])
@pytest.mark.parametrize("label", ["ShadowVar3", "ShadowVar4"])
def test_grootcv_shadow_names_avoid_labels_lightgbm_rewrites(groups, label):
    # LightGBM turns spaces into underscores, so "ShadowVar3 " takes "ShadowVar3_".
    X = pd.DataFrame(
        np.random.default_rng(7).normal(size=(80, 3)), columns=["a", label, f"{label} "]
    )
    selector = GrootCV(
        objective="l2",
        n_folds=2,
        n_iter=1,
        n_jobs=1,
        lgbm_params={"num_iterations": 2, "min_data_in_leaf": 5},
        groups=groups,
    ).fit(X, X["a"])
    assert selector.feature_names_in_.tolist() == ["a", label, f"{label} "]
    assert "a" in selector.selected_features_


def test_grootcv_unequal_width_warning_counts_the_shadow_groups():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    selector = GrootCV(
        objective="l2",
        n_folds=2,
        n_iter=1,
        n_jobs=1,
        lgbm_params={"num_iterations": 5},
        groups={"pair": ["a", "b"]},
    )
    with pytest.warns(UserWarning, match="Unequal group widths"):
        selector.fit(X, X.sum(axis=1))
    assert len(selector.exploratory_reasons_) == 1
    assert (
        "Shadow groups drawn: 8 of width 1, 8 of width 2."
        in selector.exploratory_reasons_[0]
    )
    assert selector.evidence_["exploratory"].all()


@pytest.mark.parametrize(
    "columns",
    [
        pd.date_range("2020-01-01", periods=2).as_unit("ns"),
        pd.to_timedelta([1, 2], unit="s").as_unit("ns"),
    ],
)
def test_shadow_lookups_preserve_nanosecond_labels(columns):
    X = pd.DataFrame([[2, 3]], columns=columns)
    for members in (columns.tolist(), list(columns.to_numpy())):
        assert resolve_groups(columns, {"pair": members}) == {"pair": (0, 1)}
        pd.testing.assert_frame_equal(select_columns(X, members[::-1]), X.iloc[:, ::-1])
    pd.testing.assert_frame_equal(select_columns(X, columns.to_numpy()), X)


def test_leshy_records_evidence_for_multiindex_columns():
    class ArrayRandomForestRegressor(RandomForestRegressor):
        def fit(self, X, y, sample_weight=None):
            return super().fit(X.to_numpy(), y, sample_weight=sample_weight)

    rng = np.random.default_rng(7)
    columns = pd.MultiIndex.from_tuples([("first", "signal"), ("second", "signal")])
    X = pd.DataFrame(rng.normal(size=(240, 2)), columns=columns)
    selector = Leshy(
        ArrayRandomForestRegressor(n_estimators=12, n_jobs=1),
        importance="native",
        random_state=7,
    ).fit(X, X.sum(axis=1))

    assert selector.evidence_["feature"].tolist() == list(columns)
    assert selector.get_support().any()
    pd.testing.assert_frame_equal(
        selector.transform(X), X.iloc[:, selector.get_support()]
    )


def test_grootcv_pandas_output_keeps_selected_nan_label():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(240, 2)), columns=[np.nan, "a"])
    selector = GrootCV(
        objective="l2",
        n_folds=2,
        n_iter=1,
        n_jobs=1,
        cutoff=1e6,
        lgbm_params={"num_iterations": 12, "min_data_in_leaf": 5},
        random_state=7,
    ).set_output(transform="pandas")
    selector.fit(X, X.sum(axis=1))

    assert selector.evidence_["decision"].tolist() == ["confirmed", "confirmed"]
    np.testing.assert_array_equal(selector.get_support(), [True, True])
    pd.testing.assert_frame_equal(selector.transform(X), X)


@pytest.mark.parametrize(
    "groups, expected",
    # The pair and the singleton each get seven more copies: 14 columns, then 7.
    [(None, [1, 4]), ({"pair": [0, 1]}, [1, 5, *range(20, 27)])],
)
def test_grootcv_passes_categorical_positions_for_reordered_shadows(
    groups, expected, monkeypatch
):
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {0: rng.normal(size=60), 2: ["a", "b", "c"] * 20, 1: rng.normal(size=60)}
    )
    calls = []
    set_categorical = lgb.Dataset.set_categorical_feature

    def record(dataset, categorical_feature):
        calls.append(categorical_feature)
        return set_categorical(dataset, categorical_feature)

    monkeypatch.setattr(lgb.Dataset, "set_categorical_feature", record)
    selector = GrootCV(
        objective="l2",
        n_folds=2,
        n_iter=1,
        n_jobs=1,
        lgbm_params={"num_iterations": 2, "min_data_in_leaf": 5},
        groups=groups,
    )
    if groups is None:
        selector.fit(X, X[0] + X[1])
    else:
        with pytest.warns(UserWarning, match="Unequal group widths"):
            selector.fit(X, X[0] + X[1])

    assert len(calls) >= 4
    assert all(call == expected for call in calls)


def test_group_transform_keeps_exact_labels_when_names_lose_precision():
    # With a missing label, a nullable integer index converts to float64, where
    # 2**53 + 1 and 2**53 are equal. The selected group must keep both columns.
    labels = pd.Index([2**53 + 1, 2**53, 2**53 + 3, pd.NA], dtype="Int64")
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=labels)
    y = 3 * X.iloc[:, 0] + 2 * X.iloc[:, 1] + 0.1 * rng.normal(size=len(X))
    selector = GrootCV(
        objective="l2",
        n_folds=3,
        n_iter=1,
        n_jobs=1,
        groups={"pair": labels[:2]},
        random_state=0,
    ).fit(X, y)

    np.testing.assert_array_equal(selector.get_support(), [True, True, False, False])
    pd.testing.assert_frame_equal(selector.transform(X), X.iloc[:, :2])
