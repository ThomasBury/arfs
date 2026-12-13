"""Shadow selectors keep feature names and values together in DataFrame output."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn import config_context

from arfs.feature_selection import GrootCV, Leshy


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
    pd.testing.assert_frame_equal(selector.transform(X), X[["a", "z"]])
    if local_config:
        result = selector.set_output(transform="pandas").transform(X)
    else:
        with config_context(transform_output="pandas"):
            result = selector.transform(X)
            pd.testing.assert_frame_equal(
                selector.set_output(transform="default").transform(X), X[["a", "z"]]
            )
    pd.testing.assert_frame_equal(result, X)


@pytest.mark.parametrize("label", [None, pd.NA, np.nan])
@pytest.mark.parametrize("mode", ["leshy", "grootcv"])
def test_group_support_and_transform_include_a_member_with_a_missing_label(label, mode):
    rng = np.random.default_rng(7)
    columns = pd.Index([label, "a"], dtype=object)
    X = pd.DataFrame(rng.normal(size=(240, 2)), columns=columns)
    groups = {"both": [label, "a"]}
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
