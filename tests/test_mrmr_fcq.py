"""FCQ defaults (Zhao, Anand and Wang 2019): F statistic over mean absolute correlation."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from sklearn.feature_selection import f_classif, f_regression

from arfs import association as a
from arfs.feature_selection import MinRedundancyMaxRelevance as MRMR
from arfs.feature_selection.mrmr import FLOOR


def numeric_data(task="regression", n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
    X["a2"] = X.a + 0.3 * rng.normal(size=n)
    signal = 2 * X.a + X.b + 0.5 * X.c + rng.normal(size=n)
    if task == "regression":
        return X, pd.Series(signal, name="y")
    return X, pd.Series(np.digitize(signal, [-1.5, 1.5])).map(dict(enumerate("xyz")))


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_every_pick_matches_hand_computed_fcq(task):
    X, y = numeric_data(task)
    model = MRMR(5, task=task, show_progress=False).fit(X, y)
    F = (f_regression if task == "regression" else f_classif)(X, y)[0]
    F = pd.Series(F, index=X.columns)
    pairs = X.corr().abs().clip(lower=FLOOR)
    selected, remaining = [], X.columns.tolist()
    for _ in range(5):
        if selected:
            denominator = pairs.loc[remaining, selected].mean(axis=1)
        else:
            denominator = pd.Series(1.0, index=remaining)
        score = F[remaining] / denominator
        best = score.idxmax()
        if selected:
            assert_allclose(model.ranking_.loc[best, "mrmr"], score[best], rtol=1e-9)
            assert_allclose(
                model.ranking_.loc[best, "redundancy"], denominator[best], rtol=1e-9
            )
        selected.append(best)
        remaining.remove(best)
    assert model.selected_features_ == selected
    # The mean halves a near-duplicate's penalty once two features are selected.
    assert selected[:3] == ["a", "b", "a2"]
    assert_allclose(model.relevance_[X.columns], F, rtol=1e-9)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_two_level_nominal_scores_equal_its_dummy(task):
    X, y = numeric_data(task)
    dummy = (X.a + np.random.default_rng(1).normal(size=len(X)) > 0).astype(float)
    nominal = X.assign(flag=dummy.map({0.0: "off", 1.0: "on"}).astype("category"))
    numeric = X.assign(flag=dummy)
    target = y if task == "regression" else y.astype("category")
    assert_allclose(
        a._mrmr_relevance(nominal, target, task=task)["flag"],
        a._mrmr_relevance(numeric, target, task=task)["flag"],
        rtol=1e-9,
    )
    assert_allclose(
        a._mrmr_redundancy(nominal, "flag", ["a", "b"]),
        a._mrmr_redundancy(numeric, "flag", ["a", "b"]).abs(),
        rtol=1e-9,
    )
    assert_allclose(
        a._mrmr_redundancy(nominal, "a", ["flag"]),
        a._mrmr_redundancy(numeric, "a", ["flag"]).abs(),
        rtol=1e-9,
    )


def test_integer_labels_and_misspelt_task():
    X, y = numeric_data()
    named = MRMR(3, show_progress=False).fit(X, y)
    positional = MRMR(3, show_progress=False).fit(
        X.set_axis(range(X.shape[1]), axis=1), y
    )
    assert positional.selected_features_ == [
        X.columns.get_loc(c) for c in named.selected_features_
    ]
    with pytest.raises(ValueError, match="task must be"):
        MRMR(3, task="regresion", show_progress=False).fit(X, y)


def test_only_same_domain_keeps_earlier_redundancy_after_a_domain_empties():
    rng = np.random.default_rng(0)
    n = 2000
    a1 = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "A_1": a1,
            "A_2": a1 + 0.01 * rng.normal(size=n),
            "A_3": rng.normal(size=n),
            "B_1": rng.normal(size=n),
        }
    )
    y = pd.Series(3 * a1 + 0.5 * X.A_3 + 0.8 * X.B_1 + rng.normal(size=n))
    model = MRMR(3, only_same_domain=True, show_progress=False).fit(X, y)
    assert model.selected_features_ == ["A_1", "B_1", "A_2"]
    # B_1 empties domain B; A_2 keeps its near-duplicate penalty from A_1.
    expected = (abs(np.corrcoef(X.A_1, X.A_2)[0, 1]) + FLOOR) / 2
    assert_allclose(model.ranking_.loc["A_2", "redundancy"], expected)
    assert model.redundancy.loc["A_2", "B_1"] == FLOOR


def test_fitted_selector_does_not_keep_the_training_frame():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(5000, 40))).add_prefix("x")
    y = pd.Series(X.x0 + rng.normal(size=5000))
    model = MRMR(5, show_progress=False).fit(X, y)
    assert len(pickle.dumps(model)) < X.memory_usage().sum() / 50


def test_missing_values_are_deleted_pairwise():
    X, y = numeric_data(n=2000)
    rng = np.random.default_rng(4)
    sparse = X.assign(
        rare=np.where(rng.random(len(X)) < 0.99, np.nan, rng.normal(size=len(X)))
    )
    base = MRMR(3, show_progress=False).fit(X, y)
    model = MRMR(3, show_progress=False).fit(sparse, y)
    assert_allclose(model.relevance_[X.columns], base.relevance_[X.columns], rtol=1e-12)
    assert model.selected_features_ == base.selected_features_
    observed = sparse.rare.notna()
    assert_allclose(
        model.relevance_["rare"],
        f_regression(sparse.loc[observed, ["rare"]], y[observed])[0][0],
        rtol=1e-9,
    )
    # One missing value per row still leaves most of every column usable.
    holes = X.drop(columns="a2")
    for row, column in enumerate(rng.integers(0, holes.shape[1], len(holes))):
        holes.iat[row, column] = np.nan
    assert holes.notna().all(axis=1).sum() == 0
    selected = MRMR(3, show_progress=False).fit(holes, y).selected_features_
    assert set(selected) == {"a", "b", "c"}


def test_perfect_separators_are_ordered_by_redundancy():
    classes = np.repeat(np.arange(4), 10)
    X = pd.DataFrame(
        {
            "s1": np.array([0, 1, 2, 3])[classes],
            "s2": np.array([0, 1, 3, 2])[classes],  # |r| with s1 = 0.8
            "s3": np.array([3, 0, 2, 1])[classes],  # |r| with s1 = 0.4
            "copy": 2.0 * np.array([0, 1, 2, 3])[classes] + 1,
            "noise": np.random.default_rng(0).normal(size=40),
        },
        dtype=float,
    )
    y = pd.Series(classes).astype(str)
    with np.errstate(over="raise"):
        model = MRMR(4, task="classification", show_progress=False).fit(X, y)
    # Every separator has the largest float relevance; the scores overflow.
    assert model.selected_features_ == ["s1", "s3", "s2", "copy"]
    assert_allclose(
        model.ranking_.redundancy, [0, 0.4, (0.8 + 0.2) / 2, (1 + 0.4 + 0.8) / 3]
    )


def test_identifier_like_nominal_is_unavailable_and_shortens_with_a_warning():
    X, y = numeric_data(n=200)
    X = X[["a"]].assign(row_id=[f"id{i}" for i in range(len(X))])
    for task, target in [("regression", y), ("classification", y > 0)]:
        with pytest.warns(UserWarning, match="1 of 2 predictors have no relevance score"):
            model = MRMR(2, task=task, show_progress=False).fit(X, target)
        assert model.selected_features_ == ["a"]
        assert "row_id" not in model.relevance_


def redundancy_from(pairs):
    """A custom redundancy reading symmetric pair scores keyed by frozenset."""

    def redundancy(target, features, **kwargs):
        return pd.Series([pairs[frozenset((f, target))] for f in features], index=features)

    return redundancy


def test_undefined_pairs_are_left_out_of_the_aggregate():
    X = pd.DataFrame(np.zeros((4, 4)), columns=list("abcd"))
    pairs = {frozenset("ab"): np.nan, frozenset("ac"): 0.5, frozenset("ad"): 0.5}
    pairs.update({frozenset("bc"): 0.1, frozenset("bd"): np.nan, frozenset("cd"): 0.2})
    model = MRMR(
        4,
        relevance_func=lambda **kw: pd.Series([4.0, 3.0, 1.0, 1.0], index=X.columns),
        redundancy_func=redundancy_from(pairs),
        show_progress=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, pd.Series([0.0, 1.0, 2.0, 3.0]))
    # b has no defined pair: it takes the median aggregate of its step, 0.5.
    assert [str(w.message) for w in caught] == [
        (
            "Aggregate redundancy with earlier picks is undefined for ['b']; each was "
            "scored with the median aggregate of the candidates with a defined pair "
            "at its step, or 1 when there were none."
        )
    ]
    # c and d skip their undefined pairs.
    assert model.selected_features_ == ["a", "b", "c", "d"]
    assert_allclose(
        model.ranking_.redundancy, [0, np.nan, (0.5 + 0.1) / 2, (0.5 + 0.2) / 2]
    )
    assert_allclose(model.ranking_.mrmr.iloc[1:], [3 / 0.5, 1 / 0.3, 1 / 0.35])


def test_unknown_redundancy_is_not_credited_as_low():
    # The floor would score b at 1,000 times its relevance and pick it second.
    X = pd.DataFrame(np.zeros((4, 3)), columns=list("abc"))
    pairs = {frozenset("ab"): np.nan, frozenset("ac"): 0.5, frozenset("bc"): 0.1}
    model = MRMR(
        3,
        relevance_func=lambda **kw: pd.Series([4.0, 1.0, 1.5], index=X.columns),
        redundancy_func=redundancy_from(pairs),
        show_progress=False,
    ).fit(X, pd.Series([0.0, 1.0, 2.0, 3.0]))
    # At the median, 0.5, b scores 2 against c's 3; b is then picked with c.
    assert model.selected_features_ == ["a", "c", "b"]


def test_unknown_redundancy_is_not_treated_as_full():
    # b takes the median, 0.1, and scores 25 against c's 1 / 0.05 = 20. A
    # denominator of 1 would score it 2.5, and the mean, 0.35, about 7.
    X = pd.DataFrame(np.zeros((4, 5)), columns=list("abcde"))
    pairs = {frozenset("ab"): np.nan, frozenset("ac"): 0.05, frozenset("ad"): 0.1}
    pairs[frozenset("ae")] = 0.9
    model = MRMR(
        2,
        relevance_func=lambda **kw: pd.Series([4.0, 2.5, 1.0, 1.0, 1.0], index=X.columns),
        redundancy_func=redundancy_from(pairs),
        show_progress=False,
    )
    with pytest.warns(UserWarning, match="undefined for"):
        model.fit(X, pd.Series([0.0, 1.0, 2.0, 3.0]))
    assert model.selected_features_ == ["a", "b"]
    assert_allclose(model.ranking_.mrmr["b"], 2.5 / 0.1)


@pytest.mark.parametrize("others", [0, 2])
def test_unknown_same_domain_redundancy_is_not_credited_with_cross_domain_floors(
    others,
):
    # After B_x, A_noise holds only the floor across domains; it is still unknown.
    # C columns are never compared, so their floors stay out of the median.
    names = ["A_1", "B_x", "A_noise", "A_signal"] + [f"C_{i}" for i in range(others)]
    X = pd.DataFrame(np.zeros((4, len(names))), columns=names)
    pairs = {frozenset(("A_1", "A_noise")): np.nan, frozenset(("A_1", "A_signal")): 0.3}
    relevance = [10.0, 9.0, 1.0, 3.0] + [0.01] * others
    model = MRMR(
        3,
        relevance_func=lambda **kw: pd.Series(relevance, index=X.columns),
        redundancy_func=redundancy_from(pairs),
        only_same_domain=True,
        show_progress=False,
    ).fit(X, pd.Series([0.0, 1.0, 2.0, 3.0]))
    # A_signal scores 3 / 0.1505 and the C columns 0.01 / 0.001 = 10. A_noise
    # takes A_signal's aggregate and scores 6.6; the floor, or a median over the
    # C floors, would score it 1 / 0.001 and pick it third.
    assert model.selected_features_ == ["A_1", "B_x", "A_signal"]
    assert_allclose(model.ranking_.redundancy, [0, FLOOR, (0.3 + FLOOR) / 2])


def test_signal_on_rows_disjoint_from_the_first_pick_still_comes_second():
    # With a denominator of 1, noise came second in 19 of 100 seeds, these two
    # included; with the median of the step it came second in none.
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        n = 2000
        row = np.arange(n)
        a, b = rng.normal(size=n), rng.normal(size=n)
        X = pd.DataFrame(
            {"A": np.where(row < 1000, a, np.nan), "B": np.where(row >= 1000, b, np.nan)}
        )
        for j in range(10):
            X[f"noise_{j}"] = rng.normal(size=n)
        y = pd.Series(3 * a + 3 * b + 2 * rng.normal(size=n))
        with pytest.warns(UserWarning, match="undefined for"):
            model = MRMR(2, show_progress=False).fit(X, y)
        assert set(model.selected_features_) == {"A", "B"}


def test_statistics_need_ten_residual_degrees_of_freedom():
    rng = np.random.default_rng(0)
    row = np.arange(40)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=40),
            "on_13_rows": np.where(row < 13, rng.normal(size=40), np.nan),
            "on_12_rows": np.where(row < 12, rng.normal(size=40), np.nan),
            "on_11_rows": np.where(row < 11, rng.normal(size=40), np.nan),
            "levels_30": [f"l{i % 30}" for i in row],
            "levels_31": [f"l{i % 31}" for i in row],
        }
    )
    y = pd.Series(X.a + rng.normal(size=40))
    # Mass minus 2 for a correlation, minus the number of levels for a nominal.
    assert a._mrmr_relevance(X, y).notna().to_dict() == {
        "a": True,
        "on_13_rows": True,
        "on_12_rows": True,
        "on_11_rows": False,
        "levels_30": True,
        "levels_31": False,
    }
    # An ANOVA across three classes also spends their degrees of freedom.
    classes = pd.Series(np.array(["x", "y", "z"])[row % 3])
    assert a._mrmr_relevance(X, classes, task="classification").notna().to_dict() == {
        "a": True,
        "on_13_rows": True,
        "on_12_rows": False,
        "on_11_rows": False,
        "levels_30": True,
        "levels_31": False,
    }
    # Heavy weights on few rows add no independent information.
    heavy = np.where(row < 11, 25.0, 1.0)
    relevance = a._mrmr_relevance(X[["a", "on_11_rows"]], y, sample_weight=heavy)
    assert np.isnan(relevance["on_11_rows"])
    # Light weights leave too little mass, but a rounded sum keeps the boundary.
    light = a._mrmr_relevance(X[["a", "on_13_rows"]], y, sample_weight=np.full(40, 0.5))
    assert np.isnan(light["on_13_rows"])
    tenths = pd.DataFrame({"a": np.random.default_rng(1).normal(size=120)})
    response = pd.Series(tenths.a + np.random.default_rng(2).normal(size=120))
    mass = a._pairwise_pearson(tenths, ["a"], response.to_numpy(), np.full(120, 0.1))[1]
    assert mass[0] < 12
    assert np.isfinite(a._mrmr_relevance(tenths, response, np.full(120, 0.1))["a"])


def test_redundancy_needs_ten_residual_degrees_of_freedom():
    # As for relevance: a few shared rows can be perfectly associated by chance.
    rng = np.random.default_rng(1)
    row = np.arange(40)

    def nominal_on(rows):
        return pd.Series(np.where(row < rows, np.array(["p", "q"])[row % 2], None))

    X = pd.DataFrame(
        {
            "a": rng.normal(size=40),
            "t": np.array(["x", "y", "z"])[row % 3],
            "on_13_rows": np.where(row < 13, rng.normal(size=40), np.nan),
            "on_12_rows": np.where(row < 12, rng.normal(size=40), np.nan),
            "on_11_rows": np.where(row < 11, rng.normal(size=40), np.nan),
            "levels_30": [f"l{i % 30}" for i in row],
            "levels_31": [f"l{i % 31}" for i in row],
            "two_on_13_rows": nominal_on(13),
            "two_on_12_rows": nominal_on(12),
        }
    )
    # A correlation spends 2 degrees of freedom and an eta its groups.
    numeric = ["on_12_rows", "on_11_rows", "levels_30", "levels_31"]
    assert a._mrmr_redundancy(X, "a", numeric).notna().to_dict() == {
        "on_12_rows": True,
        "on_11_rows": False,
        "levels_30": True,
        "levels_31": False,
    }
    # With a nominal target: the eta its three classes, V the larger level count.
    nominal = ["on_13_rows", "on_12_rows", "two_on_13_rows", "two_on_12_rows"]
    assert a._mrmr_redundancy(X, "t", nominal).notna().to_dict() == {
        "on_13_rows": True,
        "on_12_rows": False,
        "two_on_13_rows": True,
        "two_on_12_rows": False,
    }
    # Heavy weights on few rows add no rows; light weights leave too little mass.
    heavy = np.where(row < 11, 25.0, 1.0)
    pair = a._mrmr_redundancy(X, "a", ["on_11_rows"], sample_weight=heavy)
    assert np.isnan(pair["on_11_rows"])
    pair = a._mrmr_redundancy(X, "a", ["on_13_rows"], sample_weight=np.full(40, 0.5))
    assert np.isnan(pair["on_13_rows"])


def test_near_unique_nominal_and_sparse_noise_cannot_win_the_first_pick():
    # Without a minimum, a 199-level column on 200 rows was picked first in 19
    # of 100 seeds, and one of 100 columns observed on 4 of 2,000 rows in 21.
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 200
        sparse = np.full((n, 20), np.nan)
        for j in range(20):
            sparse[rng.choice(n, 4, replace=False), j] = rng.normal(size=4)
        X = pd.concat(
            [
                pd.DataFrame(
                    {
                        "a": rng.normal(size=n),
                        "id": [f"id{i}" for i in range(n - 1)] + ["id0"],
                    }
                ),
                pd.DataFrame(sparse).add_prefix("sparse_"),
            ],
            axis=1,
        )
        y = pd.Series(X.a + 3 * rng.normal(size=n))
        with pytest.warns(UserWarning, match="21 of 22 predictors have no relevance score"):
            model = MRMR(1, show_progress=False).fit(X, y)
        assert model.selected_features_ == ["a"]


def test_nominal_classification_relevance_matches_manova_pillai_f():
    from statsmodels.multivariate.manova import MANOVA

    rng = np.random.default_rng(3)
    n = 150
    levels = rng.integers(0, 4, n)
    classes = np.where(rng.random(n) < 0.5, levels % 3, rng.integers(0, 3, n))
    weights = rng.integers(0, 4, n)
    X = pd.DataFrame({"g": pd.Categorical(np.array(list("abcd"))[levels])})
    y = pd.Series(np.array(["x", "y", "z"])[classes])
    relevance = a._mrmr_relevance(X, y, sample_weight=weights, task="classification")
    # Independent oracle: MANOVA of the class indicators on the level dummies,
    # with frequency weights as replicated rows.
    rows = np.repeat(np.arange(n), weights)
    exog = np.eye(4)[levels[rows]]
    exog[:, 0] = 1.0
    test = MANOVA(np.eye(3)[classes[rows]][:, 1:], exog).mv_test(
        hypotheses=[("levels", np.eye(4)[1:])]
    )
    expected = test.results["levels"]["stat"].loc["Pillai's trace", "F Value"]
    assert_allclose(relevance["g"], expected, rtol=1e-7)


def test_default_redundancy_matches_independent_statistics_on_replicated_rows():
    from scipy.stats.contingency import association

    rng = np.random.default_rng(4)
    n = 150
    X = pd.DataFrame(
        {
            "x": rng.normal(size=n) + 1e4,
            "z": rng.normal(size=n),
            "g": rng.choice(list("abcd"), n).astype(object),
            "h": rng.choice(list("pqr"), n).astype(object),
        }
    )
    X["z"] += 0.5 * (X.x - 1e4)
    X.loc[rng.random(n) < 0.1, "z"] = np.nan
    X.loc[rng.random(n) < 0.1, "g"] = np.nan
    weights = rng.integers(0, 4, n)
    R = X.iloc[np.repeat(np.arange(n), weights)]

    def eta(values, groups):
        pair = pd.DataFrame({"v": values, "g": groups}).dropna()
        means = pair.groupby("g").v.transform("mean")
        between = ((means - pair.v.mean()) ** 2).sum()
        return np.sqrt(between / ((pair.v - pair.v.mean()) ** 2).sum())

    def cramer_v(left, right):
        pair = pd.DataFrame({"l": left, "r": right}).dropna()
        table = pd.crosstab(pair.l, pair.r).to_numpy()
        return association(table, method="cramer", correction=False)

    both = R[["x", "z"]].dropna()
    assert_allclose(
        a._mrmr_redundancy(X, "x", ["z", "g"], sample_weight=weights),
        [abs(np.corrcoef(both.x, both.z)[0, 1]), eta(R.x, R.g)],
        rtol=1e-10,
    )
    assert_allclose(
        a._mrmr_redundancy(X, "h", ["g", "z"], sample_weight=weights),
        [cramer_v(R.h, R.g), eta(R.z, R.h)],
        rtol=1e-10,
    )


def test_pairwise_pearson_matches_a_complete_pair_reference():
    rng = np.random.default_rng(5)
    n = 200
    vector = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "scaled": 1e4 + 10 * (vector + rng.normal(size=n)),
            "tiny": 1e-3 * rng.normal(size=n),
            "dup": vector.copy(),
            "neg": -vector,
            "constant": np.full(n, 3.0),
            "empty": np.full(n, np.nan),
        }
    )
    for name in ("scaled", "tiny", "dup", "neg"):
        X.loc[rng.random(n) < 0.2, name] = np.nan
    # A column missing on the first rows takes its origin further down.
    X.loc[:5, "scaled"] = np.nan
    vector[rng.random(n) < 0.1] = np.nan
    weights = rng.integers(0, 3, n).astype(float)
    r, mass, count = a._pairwise_pearson(X, list(X.columns), vector, weights)
    for j, name in enumerate(X.columns):
        keep = ~np.isnan(vector) & X[name].notna().to_numpy() & (weights > 0)
        assert mass[j] == weights[keep].sum() and count[j] == keep.sum()
        if name in ("constant", "empty"):
            assert np.isnan(r[j])
            continue
        rows = np.repeat(np.flatnonzero(keep), weights[keep].astype(int))
        expected = np.corrcoef(X[name].to_numpy()[rows], vector[rows])[0, 1]
        assert_allclose(r[j], expected, rtol=1e-10)
    # Exact duplicates and opposites keep the full penalty.
    assert r[2] == 1.0 and r[3] == -1.0


def test_custom_redundancy_above_one_is_not_perfect():
    X = pd.DataFrame(np.zeros((4, 3)), columns=list("abc"))
    model = MRMR(
        3,
        relevance_func=lambda **kw: pd.Series([3.0, 1.0, 2.0], index=X.columns),
        # Unbounded scores, such as mutual information in nats, can exceed 1.
        redundancy_func=lambda features, **kw: pd.Series(2.0, index=features),
        show_progress=False,
    ).fit(X, pd.Series(np.arange(4.0)))
    assert model.selected_features_ == ["a", "c", "b"]
    assert_allclose(model.ranking_.redundancy.iloc[1:], 2.0)


def test_duplicate_column_labels_are_rejected_before_scoring():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 2)), columns=["a", "a"])
    with pytest.raises(ValueError, match="unique column labels"):
        MRMR(1, show_progress=False).fit(X, pd.Series(np.arange(30.0)))


def test_vector_constant_on_a_pair_leaves_it_undefined():
    # The vector varies, but not on the rows where the column is observed.
    rng = np.random.default_rng(6)
    n = 300
    first = np.arange(n) < 100
    vector = np.where(first, 1e3 + 0.1, rng.normal(size=n))
    X = pd.DataFrame(
        {
            "on_constant_rows": np.where(first, rng.normal(size=n), np.nan),
            # Nearly constant there: only the pair's own centering keeps its digits.
            "on_close_rows": np.where(first, rng.normal(size=n), np.nan),
            "everywhere": rng.normal(size=n),
        }
    )
    close = vector.copy()
    close[first] += 1e-9 * X.on_close_rows[first] + 1e-9 * rng.normal(size=100)
    weights = rng.integers(1, 3, n).astype(float)
    r, _, _ = a._pairwise_pearson(X, ["on_constant_rows", "everywhere"], vector, weights)
    assert np.isnan(r[0]) and np.isfinite(r[1])
    r, _, _ = a._pairwise_pearson(X, ["on_close_rows"], close, weights)
    rows = np.repeat(np.flatnonzero(first), weights[first].astype(int))
    # Exact differences keep the oracle's own centering from limiting it.
    shifted = close[rows] - close[first][0]
    expected = np.corrcoef(X.on_close_rows.to_numpy()[rows], shifted)[0, 1]
    assert_allclose(r[0], expected, rtol=1e-9)
    # The column explains none of the response, and its redundancy is undefined.
    relevance = a._mrmr_relevance(X, pd.Series(vector), sample_weight=weights)
    assert relevance["on_constant_rows"] == 0.0
    X["vector"] = vector
    redundancy = a._mrmr_redundancy(X, "vector", ["on_constant_rows"], sample_weight=weights)
    assert np.isnan(redundancy["on_constant_rows"])


def test_classification_degrees_of_freedom_are_checked_on_each_predictor_rows():
    # The predictor's 12 rows leave 10 residual df; 18 rare classes on rows where
    # it is missing must not abort the fit through the frame's total mass.
    rng = np.random.default_rng(0)
    signal = np.repeat([0.0, 1.0], 6) + 0.1 * rng.normal(size=12)
    X = pd.DataFrame({"a": np.r_[signal, np.full(18, np.nan)]})
    y = pd.Series(np.r_[np.repeat(["p", "q"], 6), [f"c{i}" for i in range(18)]])
    weights = np.r_[np.ones(12), np.full(18, 0.1)]
    scores = a._mrmr_relevance(X, y, weights, task="classification")
    assert_allclose(scores["a"], f_classif(X.iloc[:12], y.iloc[:12])[0][0])


def test_pearson_relevance_is_scale_invariant_near_underflow():
    x = np.tile([0.0, 1.0, 2.0, 3.0], 3)
    y = np.tile([0.0, 1.0, 0.0, 2.0], 3)
    reference = a._mrmr_relevance(pd.DataFrame({"x": x}), pd.Series(y))
    tiny = a._mrmr_relevance(pd.DataFrame({"x": x * 1e-90}), pd.Series(y * 1e-90))
    assert_allclose(tiny, reference, rtol=1e-9)
    assert_allclose(reference["x"], f_regression(x[:, None], y)[0][0], rtol=1e-9)


def test_rows_outside_a_pair_cannot_overflow_its_correlation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=12)
    y = x + rng.normal(size=12)
    X = pd.DataFrame({"x": np.r_[x, np.nan]})
    scores = a._mrmr_relevance(X, pd.Series(np.r_[y, 1e160]))
    assert_allclose(scores["x"], f_regression(x[:, None], y)[0][0], rtol=1e-9)


def test_contingency_trace_does_not_overflow_with_large_weights():
    left = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0])
    right = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1])
    chi2, mass = a._chi_square(left, right, np.ones(12))[:2]
    big_chi2, big_mass = a._chi_square(left, right, np.full(12, 1e155))[:2]
    assert_allclose(big_chi2 / big_mass, chi2 / mass, rtol=1e-12)


def test_near_perfect_nominal_relevance_stays_finite_like_its_dummy():
    # A one-off observation of weight 1e-12 breaks the separation: the dummy's
    # ANOVA F is finite, and so must the Pillai F of the nominal form be.
    flag = np.r_[np.zeros(10), np.ones(10), 1.0]
    y = pd.Series([*np.repeat(["n", "y"], 10), "n"])
    weights = np.r_[np.ones(20), 1e-12]
    numeric = a._mrmr_relevance(pd.DataFrame({"f": flag}), y, weights, task="classification")
    nominal = a._mrmr_relevance(
        pd.DataFrame({"f": pd.Categorical(flag.astype(int).astype(str))}),
        y,
        weights,
        task="classification",
    )
    assert np.isfinite(nominal["f"]) and np.isfinite(numeric["f"])
    assert_allclose(nominal["f"], numeric["f"], rtol=1e-2)
    exact = a._mrmr_relevance(
        pd.DataFrame({"f": pd.Categorical(flag[:20].astype(int).astype(str))}),
        y.iloc[:20],
        task="classification",
    )
    assert exact["f"] == np.finfo(float).max


def test_overflowing_scores_keep_one_ulp_redundancy_order():
    top = np.finfo(float).max
    X = pd.DataFrame(np.zeros((20, 3)), columns=["c", "a", "b"])
    pairs = {"a": 0.5, "b": np.nextafter(0.5, 0.0)}

    def relevance(X, y, sample_weight=None):
        return pd.Series(top, index=X.columns)

    def redundancy(X, sample_weight, target, features):
        return pd.Series([pairs[f] for f in features], index=features)

    model = MRMR(
        2,
        relevance_func=relevance,
        redundancy_func=redundancy,
        show_progress=False,
    ).fit(X, pd.Series(np.arange(20.0)))
    assert model.selected_features_ == ["c", "b"]
