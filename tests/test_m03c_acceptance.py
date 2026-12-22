"""Frozen M03-C acceptance checks for GrootCV's grouped shadow references."""

import re
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from tests.test_m02_acceptance import (
    _check_evidence,
    _check_single_draw,
    _coded_data,
    _decoded_frames,
    _fit,
    _selector,
    _signal_data,
    _units,
)
from tests.test_m02_acceptance import (
    recorded as record_lightgbm,
)

recorded = record_lightgbm


def _grootcv(groups=None, **params):
    return _selector(
        "grootcv",
        groups=groups,
        n_iter=1,
        lgbm_params={"num_iterations": 8, "min_data_in_leaf": 5},
        **params,
    )


def check_grootcv_fold_scores(selector, X, y, row_of_code, monkeypatch, recorded):
    """Check the evidence against known signed contributions at the learner boundary."""
    predictions = []
    rng = np.random.default_rng(42)
    row_by_target = {target: row for row, target in enumerate(y)}
    training_rows = {}
    train = lgb.train
    predict = lgb.Booster.predict

    def capture_train(params, train_set, *args, **kwargs):
        rows = {
            tuple(values): row_by_target[target]
            for values, target in zip(np.asarray(train_set.data), train_set.get_label())
        }
        booster = train(params, train_set, *args, **kwargs)
        training_rows[booster] = rows
        return booster

    def contribute(booster, data, *args, **kwargs):
        if not kwargs.get("pred_contrib"):
            return predict(booster, data, *args, **kwargs)
        values = np.asarray(data)
        shape = (len(values), values.shape[1] + 1)
        contrib = rng.normal(size=shape) + rng.normal(size=shape[1])
        rows = tuple(training_rows[booster][tuple(row)] for row in values)
        predictions.append((rows, values.copy(), contrib[:, :-1].copy()))
        return contrib

    monkeypatch.setattr(lgb, "train", capture_train)
    monkeypatch.setattr(lgb.Booster, "predict", contribute)
    _fit(selector, X, y)

    frames = _decoded_frames(recorded, X, y, row_of_code)
    draws = _check_single_draw(frames, feature_mode=False)
    units = _units(X, selector.groups)
    fold_scores = []
    for rows, data, contrib in predictions:
        copies = {
            (member, rows): (name, -1)
            for name, members in units.items()
            for member in members
        }
        for name, members in units.items():
            for index, draw in enumerate(draws[members[0]]):
                source_rows = tuple(draw[row] for row in rows)
                for member in members:
                    copies[member, source_rows] = (name, index)

        signed = {}
        for values, scores in zip(data.T.astype(int), contrib.T):
            origin = values[0] // len(X)
            source_rows = tuple(row_of_code[origin][values % len(X)])
            key = copies[X.columns[origin], source_rows]
            signed[key] = signed.get(key, 0) + scores
        scores = {key: np.abs(values).mean() for key, values in signed.items()}
        total = sum(scores.values())
        fold_scores.append({key: score / total for key, score in scores.items()})

    assert len(fold_scores) == selector.n_folds * selector.n_iter
    shares = pd.DataFrame(fold_scores)
    assert not shares.isna().any().any()
    medians = shares.median()
    evidence = selector.evidence_.set_index("group")
    counts = Counter()
    for name, members in units.items():
        counts[len(members)] += len(draws[members[0]])
        reference = max(
            median
            for (unit, copy), median in medians.items()
            if copy >= 0 and len(units[unit]) == len(members)
        )
        assert evidence.loc[name, "importance"] == pytest.approx(
            medians[name, -1], rel=0, abs=1e-12
        )
        assert evidence.loc[name, "shadow_reference"] == pytest.approx(
            reference / selector.cutoff, rel=0, abs=1e-12
        )
    return counts


def test_group_shadow_counts_and_permutations_at_each_width(recorded):
    X, y, codes = _coded_data(n=60, p=48)
    columns = iter(X.columns[3:])  # three implicit singletons
    groups = {
        f"g{width}_{i}": [next(columns) for _ in range(width)]
        for width, count in [(2, 1), (3, 5), (4, 7)]
        for i in range(count)
    }
    _fit(_grootcv(groups), X, y)
    frames = _decoded_frames(recorded, X, y, codes)
    _check_single_draw(frames, feature_mode=False)
    units = _units(X, groups).values()
    for _, shadows in frames:
        assert set(shadows) == set(X.columns)
        counts, draws = Counter(), []
        for members in units:
            copies = Counter(shadows[members[0]])
            assert all(Counter(shadows[member]) == copies for member in members)
            draws.extend(copies.elements())
            counts[len(members)] += copies.total()
        assert len(set(draws)) == len(draws)
        assert counts == {1: 6, 2: 8, 3: 5, 4: 7}
        assert all(
            len(shadows[members[0]]) == {1: 2, 2: 8, 3: 1, 4: 1}[len(members)]
            for members in units
        )


def test_reference_uses_the_largest_same_width_shadow_median(monkeypatch, recorded):
    X, y, codes = _coded_data(n=60, p=7)
    groups = {"a": ["x0", "x1"], "b": ["x2", "x3"]}
    selector = _grootcv(groups, cutoff=2)
    check_grootcv_fold_scores(selector, X, y, codes, monkeypatch, recorded)
    _check_evidence(selector, X, groups, exploratory=True)


@pytest.mark.parametrize("n_features", [5, 8])
def test_singleton_groups_match_feature_support_at_five_or_more(n_features, recorded):
    X, y = _signal_data(n=120, n_noise=n_features - 2)
    feature, _ = _fit(_grootcv(), X, y)
    recorded.clear()
    grouped, _ = _fit(_grootcv({}), X, y)
    assert {data.shape[1] for data, _ in recorded} == {2 * n_features}
    assert feature.get_support().any()
    np.testing.assert_array_equal(grouped.get_support(), feature.get_support())


@pytest.mark.parametrize(
    ("groups", "copies"), [(None, 1), ({}, 2)], ids=["feature", "group"]
)
def test_singleton_shadow_counts_below_five(groups, copies, recorded):
    X, y, codes = _coded_data(n=60, p=3)
    _fit(_grootcv(groups), X, y)
    frames = _decoded_frames(recorded, X, y, codes)
    for _, shadows in frames:
        assert set(shadows) == set(X.columns)
        assert {len(draws) for draws in shadows.values()} == {copies}


def test_categorical_members_stay_categorical_in_every_shadow(monkeypatch):
    X, y, _ = _coded_data(n=60, p=3)
    X["x0"] = pd.Categorical(list("abc") * 20)
    numeric = np.r_[X["x1"], X["x2"]]
    observed = []
    train = lgb.train

    def check_categorical(params, train_set, *args, **kwargs):
        data = pd.DataFrame(train_set.data)
        columns = list(enumerate(data.items()))
        # Numeric members carry disjoint value codes, including in shadows.
        expected = {i for i, (_, col) in columns if not col.isin(numeric).any()}
        assert len(expected) == sum(col.isin(X["x1"]).all() for _, (_, col) in columns)
        categorical = train_set.categorical_feature
        if categorical == "auto":
            actual = {
                i
                for i, dtype in enumerate(data.dtypes)
                if isinstance(dtype, pd.CategoricalDtype) and not dtype.ordered
            }
        else:
            actual = {
                data.columns.get_loc(c) if isinstance(c, str) else c
                for c in categorical
            }
        assert expected and actual == expected
        observed.append(actual)
        return train(params, train_set, *args, **kwargs)

    monkeypatch.setattr(lgb, "train", check_categorical)
    _fit(_grootcv({"mixed": ["x0", "x1"]}), X, y)
    assert observed


def test_group_fits_repeat_support_evidence_and_output():
    X, y = _signal_data(n=120)
    groups = {"signal": ["s1", "s2"]}
    first, _ = _fit(_grootcv(groups, random_state=17), X, y)
    second, _ = _fit(_grootcv(groups, random_state=17), X, y)
    assert first.get_support().any()
    np.testing.assert_array_equal(first.get_support(), second.get_support())
    pd.testing.assert_frame_equal(first.evidence_, second.evidence_, check_exact=True)
    pd.testing.assert_frame_equal(
        first.transform(X), second.transform(X), check_exact=True
    )


def test_unequal_width_warning_reports_actual_shadow_counts():
    X, y, _ = _coded_data(n=60, p=5)
    _, messages = _fit(_grootcv({"pair": ["x0", "x1"]}), X, y)
    warnings = [message for message in messages if "width" in message.lower()]
    assert warnings
    text = " ".join(warnings)
    assert not re.search(
        r"\b(?:only (?:one|1)|single)[ -]+shadow\b", text, re.IGNORECASE
    )
    assert all(re.search(rf"\b{count}\b", text) for count in (6, 8)), text
