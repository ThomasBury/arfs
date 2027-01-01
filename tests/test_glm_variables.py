"""Whole-variable GLM selection: stepwise search and group lasso.

The expected values come from plain statsmodels fits of the raw columns, not from
the orthonormal bases and refits that the selectors use.
"""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose
from scipy.linalg import qr
from scipy.stats import chi2
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from arfs.feature_selection import LassoFeatureSelection, StepwiseFeatureSelection
from arfs.feature_selection._glm_groups import GroupedDesign
from arfs.feature_selection.lasso import (
    EnetGLM,
    _grouped_design,
    grid_search_cv,
    weighted_cross_val_score,
)
from arfs.preprocessing import PatsyTransformer

LINKS = sm.families.links
FAMILIES = {
    "gaussian": (None, sm.families.Gaussian()),
    "binomial": (None, sm.families.Binomial()),
    "poisson": (None, sm.families.Poisson()),
    "gamma": ("log", sm.families.Gamma(LINKS.Log())),
    "negativebinomial": (None, sm.families.NegativeBinomial()),
    "tweedie": ("log", sm.families.Tweedie(LINKS.Log(), var_power=1.5)),
}
FIXED_SCALE = {"binomial", "poisson", "negativebinomial"}


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    with threadpool_limits(limits=1):
        yield


def dummies(values, name, drop=0):
    """One-hot columns, without the level at position ``drop`` unless it is None."""
    out = pd.get_dummies(pd.Series(values), prefix=name, dtype=float)
    return out if drop is None else out.drop(columns=out.columns[drop])


def raw_data(seed=0, n=500):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.normal(size=n),
        "z": rng.normal(size=n),
        "noise": rng.normal(size=n),
        "region": rng.choice(list("abcd"), n),
        "brand": rng.choice(list("pqrst"), n),
    }, rng


def encode(raw, drop=0):
    frame = pd.DataFrame({k: raw[k] for k in ("x", "z", "noise")})
    parts = {k: dummies(raw[k], k, drop) for k in ("region", "brand")}
    groups = {k: list(v.columns) for k, v in parts.items()}
    return pd.concat([frame, *parts.values()], axis=1), groups


def respond(family, raw, rng):
    eta = 0.35 * raw["x"] + 0.8 * (raw["region"] == "c") - 0.2 * raw["z"]
    mean = np.exp(eta - 0.2)
    n = len(eta)
    draw = {
        "gaussian": lambda: eta + rng.normal(size=n),
        "binomial": lambda: rng.binomial(1, 1 / (1 + np.exp(-eta))),
        "poisson": lambda: rng.poisson(mean),
        "gamma": lambda: mean * rng.gamma(2, 0.5, n),
        "negativebinomial": lambda: rng.poisson(mean * rng.gamma(1, 1, n)),
        "tweedie": lambda: rng.gamma(np.maximum(rng.poisson(mean), 1e-12)),
    }
    return draw[family]().astype(float)


def reference_fit(X, y, columns, family, weights=None):
    exog = np.column_stack([np.ones(len(X)), X[columns].to_numpy(dtype=float)])
    # statsmodels is less accurate on redundant columns, so drop them.
    _, triangle, order = qr(exog, mode="economic", pivoting=True)
    size = np.abs(np.diag(triangle))
    exog = exog[:, np.sort(order[size > 1e-10 * size[0]])]
    return sm.GLM(y, exog, family=family, var_weights=weights).fit(tol=1e-12)


class Reference:
    """The documented criterion, recomputed from raw columns with statsmodels."""

    def __init__(self, X, y, groups, family, weights=None, level=0.05, dispersion=None):
        listed = {c for members in groups.values() for c in members}
        self.groups = {c: [c] for c in X.columns if c not in listed} | groups
        self.X, self.y, self.weights = X, y, weights
        self.family = FAMILIES[family][1]
        self.rank = {
            k: np.linalg.matrix_rank(X[v] - X[v].mean()) for k, v in self.groups.items()
        }
        m = len(self.groups)
        self.cutoff = {k: chi2.isf(level / m, r) for k, r in self.rank.items()}
        full = self.fit(self.groups)
        self.dispersion = full.pearson_chi2 / full.df_resid
        if dispersion is None and family in FIXED_SCALE:
            self.dispersion = 1.0

    def fit(self, names):
        columns = [c for name in names for c in self.groups[name]]
        return reference_fit(self.X, self.y, columns, self.family, self.weights)

    def criterion(self, names):
        cost = sum(self.cutoff[name] for name in names)
        return self.fit(names).deviance / self.dispersion + cost

    def neighbours(self, names):
        names = set(names)
        outside = set(self.groups) - names
        yield from (names - {i} for i in names)
        yield from (names | {o} for o in outside)
        yield from ((names - {i}) | {o} for i in names for o in outside)
        yield from (names | set(pair) for pair in combinations(sorted(outside), 2))


# ----------------------------------------------------------------- stepwise search
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("family", list(FAMILIES))
def test_stepwise_finds_the_best_subset_of_an_exhaustive_search(family, weighted):
    raw, rng = raw_data()
    X, groups = encode(raw)
    y = respond(family, raw, rng)
    weights = rng.uniform(0.5, 2, len(y)) if weighted else None
    selector = StepwiseFeatureSelection(family, FAMILIES[family][0], groups).fit(
        X, y, weights
    )
    reference = Reference(X, y, groups, family, weights)
    subsets = [
        subset
        for size in range(len(reference.groups) + 1)
        for subset in combinations(reference.groups, size)
    ]
    scores = {frozenset(subset): reference.criterion(subset) for subset in subsets}
    best = min(scores, key=scores.get)

    assert best  # The data has a signal, so the check is not empty.
    assert set(selector.selected_groups_) == best
    assert_allclose(selector.criterion_, scores[best], rtol=1e-6)
    assert_allclose(selector.dispersion_, reference.dispersion, rtol=1e-6)
    for variables, value in selector.models_[["variables", "criterion"]].itertuples(
        index=False
    ):
        assert_allclose(value, scores[frozenset(variables)], rtol=1e-6)


def test_evidence_reports_the_scaled_deviance_drop_and_cutoff():
    raw, rng = raw_data(1)
    X, groups = encode(raw)
    y = respond("poisson", raw, rng)
    selector = StepwiseFeatureSelection("poisson", groups=groups).fit(X, y)
    reference = Reference(X, y, groups, "poisson")
    chosen = set(selector.selected_groups_)
    evidence = selector.evidence_.set_index("variable")
    assert list(evidence.index) == ["x", "z", "noise", "region", "brand"]
    assert evidence.n_columns.tolist() == [1, 1, 1, 3, 4]
    for name, row in evidence.iterrows():
        without, present = chosen - {name}, chosen | {name}
        drop = reference.fit(without).deviance - reference.fit(present).deviance
        assert_allclose(row.deviance_drop, drop, rtol=1e-5, atol=1e-6)
        assert_allclose(row.cutoff, reference.cutoff[name])
        assert row.selected == (name in chosen)
        assert row.selected == (row.deviance_drop > row.cutoff)


def test_exact_refits_decide_even_if_the_score_statistics_mislead(monkeypatch):
    raw, rng = raw_data(2)
    X, groups = encode(raw)
    y = respond("poisson", raw, rng)
    expected = StepwiseFeatureSelection("poisson", groups=groups).fit(X, y)

    def misleading(self, fit, kept, additions):
        return 1e6 + np.random.default_rng(0).normal(size=len(additions))

    monkeypatch.setattr(GroupedDesign, "entry_statistics", misleading)
    selector = StepwiseFeatureSelection("poisson", groups=groups).fit(X, y)
    assert set(selector.selected_groups_) == set(expected.selected_groups_)
    reference = Reference(X, y, groups, "poisson")
    best = reference.criterion(selector.selected_groups_)
    neighbours = reference.neighbours(selector.selected_groups_)
    assert all(reference.criterion(s) >= best - 1e-6 for s in neighbours)


def test_a_pair_that_only_helps_together_is_found_without_the_full_model():
    # More columns than rows: the search can only start from the empty model.
    rng = np.random.default_rng(0)
    n = 60
    # Centered and uncorrelated; "own" is the part of b that a does not explain.
    basis, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 3))]))
    a, own, error = np.sqrt(n) * basis[:, 1:].T
    b = 0.97 * a + np.sqrt(1 - 0.97**2) * own
    noise = pd.DataFrame(rng.normal(size=(n, 65)), columns=[f"n{i}" for i in range(65)])
    X = pd.concat([pd.DataFrame({"a": a, "b": b}), noise], axis=1)
    y = 1.2 * own + error
    cutoff = chi2.isf(0.05 / 67, 1)

    def criterion(*names):
        fit = reference_fit(X, y, list(names), sm.families.Gaussian())
        return fit.deviance + cutoff * len(names)

    # Neither variable is worth adding alone.
    assert min(criterion("a"), criterion("b")) > criterion()
    selector = StepwiseFeatureSelection(dispersion=1.0).fit(X, y)
    assert list(selector.starts_.index) == ["empty"]
    assert set(selector.selected_groups_) == {"a", "b"}
    assert_allclose(selector.criterion_, criterion("a", "b"))


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_stepwise_does_not_depend_on_column_or_mapping_order(family):
    raw, rng = raw_data(3)
    X, groups = encode(raw)
    X["x_copy"] = X["x"]  # An exact tie with x.
    y = respond(family, raw, rng)
    selector = StepwiseFeatureSelection(family, groups=groups).fit(X, y)
    assert len({"x", "x_copy"} & set(selector.selected_groups_)) == 1
    # The tie is visible to the user.
    assert selector.models_.difference[1] == pytest.approx(0, abs=1e-6)
    for seed in range(8):
        order = np.random.default_rng(seed).permutation(X.shape[1])
        shuffled = {k: groups[k][::-1] for k in reversed(groups)}
        other = StepwiseFeatureSelection(family, groups=shuffled).fit(
            X.iloc[:, order], y
        )
        assert set(other.selected_groups_) == set(selector.selected_groups_)
        assert other.criterion_ == selector.criterion_
        assert set(other.get_feature_names_out()) == set(
            selector.get_feature_names_out()
        )
        # Output columns follow the input.
        assert list(other.selected_features_) == [
            c for c in X.columns[order] if c in set(other.selected_features_)
        ]


def test_a_variable_that_did_not_converge_cannot_be_selected(monkeypatch):
    raw, rng = raw_data()
    X, groups = encode(raw)
    y = respond("poisson", raw, rng)
    refit = GroupedDesign.refit

    def failing(self, chosen, **kwargs):
        region = self.names.index("region")
        return None if region in chosen else refit(self, chosen, **kwargs)

    monkeypatch.setattr(GroupedDesign, "refit", failing)
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        selector = StepwiseFeatureSelection("poisson", groups=groups).fit(X, y)
    assert "region" not in selector.selected_groups_
    assert "x" in selector.selected_groups_
    assert list(selector.starts_.index) == ["empty"]
    evidence = selector.evidence_.set_index("variable")
    assert np.isnan(evidence.deviance_drop["region"])
    assert not any("region" in variables for variables in selector.models_.variables)


# ---------------------------------------------------------------------- dispersion
def test_overdispersed_counts_need_the_pearson_estimate():
    selected = {None: 0, "pearson": 0}
    for seed in range(10):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(800, 6)), columns=list("abcdef"))
        y = rng.poisson(2 * rng.gamma(0.5, 2, 800)).astype(float)
        for dispersion in selected:
            fit = StepwiseFeatureSelection("poisson", dispersion=dispersion).fit(X, y)
            selected[dispersion] += len(fit.selected_groups_)
            assert (fit.dispersion_ > 2) == (dispersion == "pearson")
    assert selected["pearson"] <= 1
    assert selected[None] >= 5


@pytest.mark.parametrize("family", ["gaussian", "gamma", "tweedie", "poisson"])
def test_an_estimated_dispersion_ignores_the_unit_of_the_weights(family):
    raw, rng = raw_data(4)
    X, groups = encode(raw)
    y = respond(family, raw, rng)
    weights = rng.uniform(0.5, 2, len(y))
    fits = [
        StepwiseFeatureSelection(
            family, FAMILIES[family][0], groups, dispersion="pearson"
        ).fit(X, y, weights * unit)
        for unit in (1, 1e-14, 1e8)
    ]
    for fit in fits[1:]:
        assert list(fit.selected_groups_) == list(fits[0].selected_groups_)
        assert_allclose(fit.criterion_, fits[0].criterion_, rtol=1e-6)


def test_the_dispersion_is_not_guessed_when_it_cannot_be_estimated():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 25))).rename(columns=str)
    y = X["0"] * 3 + rng.normal(size=40)
    with pytest.raises(ValueError, match="dispersion cannot be estimated"):
        StepwiseFeatureSelection().fit(X, y)
    assert "0" in StepwiseFeatureSelection(dispersion=1.0).fit(X, y).selected_groups_
    perfect = X[["0", "1"]]
    with pytest.raises(ValueError, match="dispersion cannot be estimated"):
        StepwiseFeatureSelection().fit(perfect, perfect["0"] * 2)


# ------------------------------------------------------------------ hard responses
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("weighted", [False, True])
def test_refit_matches_statsmodels(family, weighted):
    raw, rng = raw_data(5, 300)
    X, groups = encode(raw)
    y = respond(family, raw, rng)
    weights = rng.uniform(0.1, 3, len(y)) if weighted else None
    design = _grouped_design(
        X, y, weights, groups, family, FAMILIES[family][0], True, 1.5
    )
    fit = design.refit(tuple(design.candidates))
    expected = reference_fit(X, y, list(X.columns), FAMILIES[family][1], weights)
    assert_allclose(fit.deviance, expected.deviance, rtol=1e-8)
    mean = design.family.link.inverse(design.predictor(design.candidates, fit))
    assert_allclose(mean, expected.fittedvalues, rtol=1e-3)


@pytest.mark.parametrize("family", ["gaussian", "poisson", "gamma"])
def test_refit_without_intercept_matches_statsmodels(family):
    # The canonical Gamma link rejects a zero predictor, the usual start.
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(1, 2, size=(200, 2)), columns=list("ab"))
    y = rng.gamma(4, 1 / (4 * (X.a + 0.5 * X.b).to_numpy()))
    if family == "poisson":
        y = np.round(3 * y)
    design = _grouped_design(X, y, None, {}, family, None, False, 1.5)
    default = {"gamma": sm.families.Gamma()}.get(family, FAMILIES[family][1])
    expected = sm.GLM(y, X, family=default).fit()
    assert_allclose(design.refit((0, 1)).deviance, expected.deviance, rtol=1e-8)


def test_refit_keeps_a_direction_that_near_copies_share():
    a = np.tile([-1.0, -1, 1, 1], 10)
    b = np.tile([-1.0, 1, -1, 1], 10)
    X = pd.DataFrame({"a": a, "near": a + 1e-7 * b, "copy": a})
    design = _grouped_design(X, b, None, {}, "gaussian", None, True, 1.5)
    assert design.rank(design.candidates) == 3
    assert design.refit(tuple(design.candidates)).deviance < 1e-8


@pytest.mark.parametrize("groups", [{}, {"both": ["a", "near"]}])
@pytest.mark.parametrize("gap", [1.5e-9, 5e-9, 1e-7, 1e-3])
def test_group_lasso_refits_every_direction_that_it_counts(gap, groups):
    a = np.tile([-1.0, -1, 1, 1], 10)
    b = np.tile([-1.0, 1, -1, 1], 10)
    X = pd.DataFrame({"a": a, "near": a + gap * b})
    model = EnetGLM(alpha=0, L1_wt=1.0, groups=groups).fit(X, b)
    explained = model.deviance_ < 1e-3
    assert model.n_params_ == 2 + explained
    assert explained or gap < 5e-9


def test_a_level_without_events_is_compared_by_its_limiting_deviance():
    rng = np.random.default_rng(0)
    level = np.repeat(list("abc"), 200)
    X, groups = dummies(level, "level"), {"level": ["level_b", "level_c"]}
    X["noise"] = rng.normal(size=600)
    y = np.where(level == "c", 0, rng.poisson(0.5, 600)).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = StepwiseFeatureSelection("poisson", groups=groups).fit(X, y)
    assert list(fit.selected_groups_) == ["level"]
    # Without events in c, the best mean of c tends to zero.
    rates = pd.Series(y).groupby(level).transform("mean").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(y > 0, y * np.log(y / rates), 0)
    limit = 2 * np.sum(logs - (y - rates))
    cutoff = chi2.isf(0.05 / 2, 2)
    assert_allclose(fit.criterion_, limit + cutoff, rtol=1e-6)


def test_complete_separation_selects_the_separating_variable():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    y = (X.b > 0).astype(float)
    fit = StepwiseFeatureSelection("binomial").fit(X, y)
    assert list(fit.selected_groups_) == ["b"]
    assert np.isfinite(fit.criterion_)


@pytest.mark.parametrize("method", ["stepwise", "lasso"])
def test_zero_weight_rows_are_left_out(method):
    raw, rng = raw_data(6)
    X, groups = encode(raw)
    y = respond("gaussian", raw, rng)
    weights = np.where(np.arange(len(y)) < 350, 1.0, 0.0)
    y[350:] += 50 * X.noise[350:]
    selector = SELECTORS[method]("gaussian", groups)
    weighted = selector.fit(X, y, weights)
    names = list(weighted.selected_groups_)
    assert "noise" not in names
    kept = SELECTORS[method]("gaussian", groups).fit(X[:350], y[:350], weights[:350])
    assert list(kept.selected_groups_) == names


# ---------------------------------------------------------------- both selectors
SELECTORS = {
    "stepwise": lambda family, groups: StepwiseFeatureSelection(
        family, FAMILIES[family][0], groups
    ),
    "lasso": lambda family, groups: LassoFeatureSelection(
        family, FAMILIES[family][0], n_iterations=15, n_jobs=1, groups=groups
    ),
}


def codings(raw):
    """Equivalent codings of the same data."""
    yield encode(raw, 0)
    yield encode(raw, -1)
    yield encode(raw, None)  # Every level: redundant with the intercept.
    X, groups = encode(raw, 0)  # Sum coding: the reference level is -1.
    for name in groups:
        reference = raw[name] == min(raw[name])
        X.loc[reference, groups[name]] = -1.0
    yield X, groups


@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("method", list(SELECTORS))
def test_selection_does_not_depend_on_the_coding(method, family):
    raw, rng = raw_data(7, 1000)
    y = respond(family, raw, rng)
    weights = rng.uniform(0.5, 2, len(y))
    results, means, predictions = [], [], []
    for X, groups in codings(raw):
        selector = SELECTORS[method](family, groups).fit(X, y, weights)
        results.append(list(selector.selected_groups_))
        if method == "lasso":
            predictions.append(selector.best_estimator_.predict(X))
        kept = selector.transform(X)
        expected = [
            c
            for name in selector.selected_groups_
            for c in ([name] if name in X else groups[name])
        ]
        assert list(kept.columns) == expected
        means.append(
            reference_fit(X, y, expected, FAMILIES[family][1], weights).fittedvalues
        )
    assert results[0]
    assert all(result == results[0] for result in results)
    for mean in means[1:]:
        assert_allclose(mean, means[0], rtol=1e-5)
    for prediction in predictions:
        assert_allclose(prediction, means[0], rtol=1e-3)


@pytest.mark.parametrize("method", list(SELECTORS))
def test_a_supplied_constant_is_the_intercept_and_is_kept(method):
    raw, rng = raw_data(8)
    X, groups = encode(raw)
    y = respond("gaussian", raw, rng)
    plain = SELECTORS[method]("gaussian", groups).fit(X, y)
    X.insert(2, "const", 2.0)
    X["other"] = 7.0
    X["zero"] = 0.0
    selector = SELECTORS[method]("gaussian", groups).fit(X, y)
    assert list(selector.selected_groups_) == list(plain.selected_groups_)
    assert set(selector.selected_features_) == {*plain.selected_features_, "const"}
    assert "const" not in selector.groups_
    with pytest.raises(ValueError, match="intercept column"):
        SELECTORS[method]("gaussian", {"bad": ["const", "x"]}).fit(X, y)


@pytest.mark.parametrize("method", list(SELECTORS))
def test_a_group_with_a_zero_column_is_kept_whole(method):
    raw, rng = raw_data(9)
    X, groups = encode(raw)
    y = respond("gaussian", raw, rng)
    X["region_unseen"] = 0.0
    groups["region"].append("region_unseen")
    selector = SELECTORS[method]("gaussian", groups).fit(X, y)
    assert "region" in selector.selected_groups_
    assert set(groups["region"]) <= set(selector.get_feature_names_out())


@pytest.mark.parametrize("method", list(SELECTORS))
def test_invalid_groups_and_values_are_rejected(method):
    raw, rng = raw_data()
    X, groups = encode(raw)
    y = respond("gaussian", raw, rng)

    def fit(groups, X=X):
        return SELECTORS[method]("gaussian", groups).fit(X, y)

    with pytest.raises(ValueError, match="'infer' or a mapping"):
        fit("terms")
    with pytest.raises(ValueError, match="absent from the fitted input"):
        fit({"g": ["missing"]})
    with pytest.raises(ValueError, match="one unassigned fitted column"):
        fit({"g": ["x"], "h": ["x"]})
    with pytest.raises(ValueError, match="needs the metadata of a Patsy design"):
        fit("infer")
    with pytest.raises(ValueError, match="finite numbers"):
        fit(groups, X.assign(x=np.nan))


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"level": 0}, "level must be"),
        ({"level": 1}, "level must be"),
        ({"level": True}, "level must be"),
        ({"dispersion": 0}, "dispersion must be"),
        ({"dispersion": np.nan}, "dispersion must be"),
        ({"dispersion": "deviance"}, "dispersion must be"),
    ],
)
def test_invalid_level_and_dispersion_are_rejected(params, message):
    raw, rng = raw_data(n=100)
    X, groups = encode(raw)
    y = respond("gaussian", raw, rng)
    for selector in (
        StepwiseFeatureSelection(**params),
        LassoFeatureSelection(groups=groups, score="level", n_jobs=1, **params),
    ):
        with pytest.raises(ValueError, match=message):
            selector.fit(X, y)


def test_stepwise_accepts_arrays():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X[:, 1] + rng.normal(size=200)
    selector = StepwiseFeatureSelection(groups={"pair": ["pred_0", "pred_1"]}).fit(X, y)
    assert selector.get_support().tolist() == [True, True, False]
    assert_allclose(selector.transform(X), X[:, :2])
    with pytest.raises(ValueError, match="number of input features"):
        selector.transform(X[:, :2])


# --------------------------------------------------------------------- group lasso
def kkt_violation(design, alpha, coef):
    """Largest violation of the optimality conditions, from the raw definition."""
    offset = int(design.intercept)
    mean = design.family.link.inverse(design.matrix @ coef)
    weights = 1.0 if design.weights is None else design.weights
    slope = design.family.link.deriv(mean)
    residual = weights * (design.y - mean) / (design.family.variance(mean) * slope)
    gradient = -design.matrix.T @ residual / len(design.y)
    worst = np.abs(gradient[:offset]).max(initial=0)
    for block in design.blocks:
        cut = alpha * np.sqrt(block.stop - block.start)
        size = np.linalg.norm(coef[block])
        if size:
            gap = np.linalg.norm(gradient[block] + cut * coef[block] / size)
        else:
            gap = max(np.linalg.norm(gradient[block]) - cut, 0)
        worst = max(worst, gap)
    return worst


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("family", list(FAMILIES))
def test_group_lasso_solution_is_optimal(family, weighted):
    raw, rng = raw_data(10, 300)
    X, groups = encode(raw)
    y = respond(family, raw, rng)
    weights = rng.uniform(0.2, 3, len(y)) if weighted else None
    design = _grouped_design(
        X, y, weights, groups, family, FAMILIES[family][0], True, 1.5
    )
    top = design.alpha_max()
    sizes = []
    for share in (0.99, 0.3, 0.05, 0.001):
        coef, converged = design.solve_group_lasso(share * top)
        assert converged
        assert kkt_violation(design, share * top, coef) <= 2e-6 * top
        chosen, _ = design.group_lasso(share * top)
        assert chosen == [i for i, b in enumerate(design.blocks) if coef[b].any()]
        sizes.append(len(chosen))
    assert design.group_lasso(top)[0] == []
    assert sizes[0] >= 1
    assert sizes[-1] == 5


@pytest.mark.parametrize("unit", [1e-10, 1e6])
def test_group_lasso_follows_the_unit_of_the_weights(unit):
    raw, rng = raw_data(14)
    X, groups = encode(raw)
    y = respond("poisson", raw, rng)
    weights = rng.uniform(0.5, 2, len(y))
    coefs = []
    for scale in (1, unit):
        design = _grouped_design(
            X, y, weights * scale, groups, "poisson", None, True, 1.5
        )
        coef, converged = design.solve_group_lasso(0.05 * design.alpha_max())
        assert converged
        coefs.append(coef)
    assert_allclose(coefs[1], coefs[0], atol=1e-4)


def test_group_lasso_of_single_columns_matches_the_column_lasso():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    X = (X - X.mean()) / X.std(ddof=0)
    y = rng.poisson(np.exp(0.4 * X.a - 0.2 * X.b)).astype(float)
    design = _grouped_design(X, y, None, {}, "poisson", None, True, 1.5)
    coef, _ = design.solve_group_lasso(0.03)
    signs = np.sign((design.matrix[:, 1:] * X).sum())
    expected = sm.GLM(y, sm.add_constant(X), family=sm.families.Poisson())
    expected = expected.fit_regularized(
        alpha=[0, 0.03, 0.03, 0.03, 0.03], L1_wt=1.0, cnvrg_tol=1e-12, maxiter=500
    )
    assert_allclose(coef[1:] * signs, expected.params[1:], atol=1e-5)


def test_group_lasso_refit_is_unpenalized_and_counts_the_rank():
    raw, rng = raw_data(11)
    X, groups = encode(raw, None)  # Redundant one-hot columns.
    y = respond("poisson", raw, rng)
    model = EnetGLM("poisson", alpha=0.03, L1_wt=1.0, groups=groups).fit(X, y)
    assert "region" in model.selected_groups_
    columns = [
        c
        for name in model.selected_groups_
        for c in ([name] if name in X else groups[name])
    ]
    expected = reference_fit(X, y, columns, sm.families.Poisson())
    assert_allclose(model.deviance_, expected.deviance, rtol=1e-7)
    assert_allclose(model.predict(X), expected.fittedvalues, rtol=1e-5)
    # The last level is redundant with the intercept, and acts as the reference.
    assert model.coef_[list(model.design_feature_names_).index("region_d")] == 0
    pvalues = model.pvalues_[[0, *(list(X.columns).index(c) + 1 for c in columns)]]
    kept = [i for i, c in enumerate(columns) if c not in ("region_d", "brand_t")]
    direct = sm.GLM(
        y, sm.add_constant(X[[columns[i] for i in kept]]), family=sm.families.Poisson()
    ).fit()
    assert_allclose(pvalues[[0, *(i + 1 for i in kept)]], direct.pvalues, rtol=1e-4)
    rank = 1 + sum(
        len(groups.get(n, "1")) - (n in groups) for n in model.selected_groups_
    )
    assert model.n_params_ == rank
    assert_allclose(model.bic_, -2 * expected.llf + np.log(len(y)) * rank)
    for params in ({"L1_wt": 0.5}, {"alpha": np.full(X.shape[1] + 1, 0.1)}):
        with pytest.raises(ValueError, match="groups needs"):
            EnetGLM(**{"L1_wt": 1.0, "groups": groups, **params}).fit(X, y)


def test_group_lasso_refit_follows_the_unit_of_a_column():
    raw, rng = raw_data(15)
    X, groups = encode(raw)
    y = respond("poisson", raw, rng)
    models = [
        EnetGLM("poisson", alpha=0.02, L1_wt=1.0, groups=groups).fit(
            X.assign(x=X.x * unit), y
        )
        for unit in (1, 1e-16, 1e12)
    ]
    assert "x" in models[0].selected_groups_
    for model, unit in zip(models[1:], (1e-16, 1e12), strict=True):
        assert_allclose(model.deviance_, models[0].deviance_, rtol=1e-8)
        prediction = model.predict(X.assign(x=X.x * unit))
        assert_allclose(prediction, models[0].predict(X), rtol=1e-5)


@pytest.mark.parametrize("family", ["gaussian", "poisson", "gamma"])
def test_level_score_uses_the_stepwise_criterion(family):
    raw, rng = raw_data(12)
    X, groups = encode(raw)
    y = respond(family, raw, rng)
    link = FAMILIES[family][0]
    reference = Reference(X, y, groups, family)
    design = _grouped_design(X, y, None, groups, family, link, True, 1.5)
    grid = design.alpha_max() * np.logspace(-3, 0, 12)
    criteria = [
        reference.criterion([design.names[i] for i in design.group_lasso(alpha)[0]])
        for alpha in grid
    ]
    best = grid_search_cv(
        X, y, None, 12, family, link, score="level", n_jobs=1, groups=groups
    )
    assert_allclose(reference.criterion(best.selected_groups_), min(criteria))
    stepwise = StepwiseFeatureSelection(family, link, groups).fit(X, y)
    assert stepwise.criterion_ <= min(criteria) + 1e-6


def test_lasso_scores_need_valid_combinations():
    raw, rng = raw_data(n=100)
    X, groups = encode(raw)
    y = respond("gaussian", raw, rng)
    with pytest.raises(ValueError, match="needs groups"):
        LassoFeatureSelection(score="level", n_jobs=1).fit(X, y)
    with pytest.raises(ValueError, match="Invalid score"):
        LassoFeatureSelection(score="ebic", groups=groups, n_jobs=1).fit(X, y)


def test_unconverged_group_lasso_warns(monkeypatch):
    raw, rng = raw_data(n=200)
    X, groups = encode(raw)
    y = respond("gaussian", raw, rng)
    solve = GroupedDesign.solve_group_lasso
    monkeypatch.setattr(
        GroupedDesign,
        "solve_group_lasso",
        lambda self, alpha, l1_wt: solve(self, alpha, max_iter=1),
    )
    with pytest.warns(ConvergenceWarning, match="group lasso did not converge"):
        model = EnetGLM(alpha=0.01, L1_wt=1.0, groups=groups).fit(X, y)
    assert not model.result.converged


def test_an_unconverged_refit_cannot_win_the_group_lasso_search(monkeypatch):
    raw, rng = raw_data(n=200)
    X, groups = encode(raw)
    y = respond("poisson", raw, rng)
    monkeypatch.setattr(GroupedDesign, "refit", lambda self, chosen: None)
    for score in ("bic", "level", "deviance"):
        with pytest.raises(ValueError, match="did not converge"):
            grid_search_cv(X, y, family="poisson", score=score, groups=groups, n_jobs=1)


def test_group_lasso_refit_keeps_valid_gamma_means():
    # Under the inverse link, plain iterations can end at negative means.
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("abc"))
        y = np.exp(0.8 * X.a.to_numpy()) * rng.gamma(1, 1, 60) + 1e-3
        model = EnetGLM("gamma", alpha=0, L1_wt=1.0, groups={}).fit(X, y)
        assert (model.predict(X) > 0).all()
        design = _grouped_design(X, y, None, {}, "gamma", None, True, 1.5)
        best = design.refit(tuple(design.candidates))
        assert_allclose(model.deviance_, best.deviance, rtol=1e-6)


def test_the_full_start_accepts_redundant_columns():
    # 42 columns for 40 rows, but only 4 independent directions.
    rng = np.random.default_rng(0)
    basis, _ = np.linalg.qr(np.column_stack([np.ones(40), rng.normal(size=(40, 4))]))
    u, v, w, error = np.sqrt(40) * basis[:, 1:].T
    X = pd.DataFrame({f"copy{i}": u for i in range(38)})
    X = X.assign(second=u + 0.1 * v, third=u + 0.2 * v + 0.01 * w)
    selector = StepwiseFeatureSelection().fit(X, 2 * w + error)
    assert list(selector.starts_.index) == ["empty", "full"]
    assert len(selector.selected_groups_) == 3


# ---------------------------------------------------- tables that are not encoded
def original_table(raw):
    return pd.DataFrame({k: raw[k] for k in ("x", "z", "noise", "region", "brand")})


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("method", list(SELECTORS))
def test_an_original_table_gives_the_same_variables_as_its_dummies(
    method, family, weighted
):
    raw, rng = raw_data(16, 800)
    y = respond(family, raw, rng)
    weights = rng.uniform(0.5, 2, len(y)) if weighted else None
    encoded, groups = encode(raw)
    table = original_table(raw)
    expected = SELECTORS[method](family, groups).fit(encoded, y, weights)
    selector = SELECTORS[method](family, None).fit(table, y, weights)
    assert len(selector.selected_groups_)
    assert list(selector.selected_groups_) == list(expected.selected_groups_)
    assert selector.groups_ == {name: (name,) for name in table}
    assert list(selector.get_feature_names_out()) == list(selector.selected_groups_)
    pd.testing.assert_frame_equal(
        selector.transform(table), table[list(selector.selected_groups_)]
    )
    if method == "stepwise":
        assert_allclose(selector.criterion_, expected.criterion_, rtol=1e-8)
        assert selector.evidence_["rank"].tolist() == [1, 1, 1, 3, 4]
    else:
        assert_allclose(
            selector.best_estimator_.predict(table),
            expected.best_estimator_.predict(encoded),
            rtol=1e-5,
        )


@pytest.mark.parametrize("method", list(SELECTORS))
def test_an_original_table_does_not_depend_on_order_or_text_type(method):
    raw, rng = raw_data(17)
    table = original_table(raw)
    y = respond("gaussian", raw, rng)
    expected = set(SELECTORS[method]("gaussian", None).fit(table, y).selected_groups_)
    assert "region" in expected
    for dtype in (object, "string", "category"):
        order = rng.permutation(5)
        other = table.astype({"region": dtype, "brand": dtype}).iloc[:, order]
        selector = SELECTORS[method]("gaussian", None).fit(other, y)
        assert set(selector.selected_groups_) == expected
        assert (
            selector.transform(other).dtypes == other.dtypes[selector.support_]
        ).all()
    array = table.to_numpy(dtype=object)
    selector = SELECTORS[method]("gaussian", None).fit(array, y)
    assert {table.columns[i] for i in np.flatnonzero(selector.support_)} == expected


@pytest.mark.parametrize("method", list(SELECTORS))
def test_a_mapping_can_join_original_columns(method):
    raw, rng = raw_data(18)
    table = original_table(raw)
    y = respond("gaussian", raw, rng)
    selector = SELECTORS[method]("gaussian", {"joint": ["region", "noise"]})
    selector.fit(table, y)
    assert "joint" in selector.selected_groups_
    assert {"region", "noise"} <= set(selector.selected_features_)
    assert selector.groups_["joint"] == ("noise", "region")


@pytest.mark.parametrize("method", list(SELECTORS))
def test_numeric_codes_are_levels_only_with_the_category_type(method):
    rng = np.random.default_rng(0)
    code = rng.integers(1, 5, 600)
    table = pd.DataFrame({"code": code, "flag": rng.random(600) < 0.5})
    y = 1.5 * np.isin(code, [1, 4]) + rng.normal(size=600)  # No linear trend.
    assert not len(SELECTORS[method]("gaussian", {}).fit(table, y).selected_groups_)
    table["code"] = table["code"].astype("category")
    selector = SELECTORS[method]("gaussian", None).fit(table, y)
    assert list(selector.selected_groups_) == ["code"]


@pytest.mark.parametrize("method", list(SELECTORS))
def test_binned_numbers_are_one_variable(method):
    rng = np.random.default_rng(0)
    age = rng.uniform(18, 80, 600)
    table = pd.DataFrame(
        {"age": pd.cut(age, [0, 30, 50, 100]), "z": rng.normal(size=600)}
    )
    y = 1.0 * (age < 30) + rng.normal(size=600)
    selector = SELECTORS[method]("gaussian", None).fit(table, y)
    assert list(selector.selected_groups_) == ["age"]


@pytest.mark.parametrize("method", list(SELECTORS))
def test_overlapping_intervals_are_levels(method):
    rng = np.random.default_rng(0)
    code = rng.integers(0, 3, 600)
    bands = pd.IntervalIndex.from_tuples([(0, 2), (1, 3), (5, 6)])
    table = pd.DataFrame({"band": pd.Categorical.from_codes(code, bands)})
    y = 1.5 * (code == 1) + rng.normal(size=600)
    selector = SELECTORS[method]("gaussian", None).fit(table, y)
    assert list(selector.selected_groups_) == ["band"]


def test_a_number_inside_an_interval_is_not_a_level():
    age = np.random.default_rng(0).uniform(0, 2, 200)
    table = pd.DataFrame({"age": pd.cut(age, [0, 1, 2])})
    model = EnetGLM(alpha=0, L1_wt=1.0).fit(table, age)
    expected = pd.Series(age).groupby(age > 1).transform("mean")
    assert_allclose(model.predict(table), expected)
    with pytest.raises(ValueError, match="'age' has the level 0.5"):
        model.predict(pd.DataFrame({"age": [0.5, 1.5]}))


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("method", list(SELECTORS))
def test_a_single_level_is_not_an_intercept(method, intercept):
    raw, rng = raw_data(19)
    table = original_table(raw).assign(country="BE", empty=pd.Categorical(["u"] * 500))
    y = respond("gaussian", raw, rng) + 5.0 * intercept
    selector = SELECTORS[method]("gaussian", None).set_params(fit_intercept=intercept)
    selector.fit(table, y)
    assert "region" in selector.selected_groups_
    assert not {"country", "empty"} & set(selector.selected_features_)


@pytest.mark.parametrize("method", list(SELECTORS))
def test_identifiers_and_missing_levels_are_rejected(method):
    raw, rng = raw_data(n=200)
    table = original_table(raw)
    y = respond("gaussian", raw, rng)
    with pytest.raises(ValueError, match="'policy' has 200 levels for 200 rows"):
        SELECTORS[method]("gaussian", None).fit(
            table.assign(policy=[f"p{i}" for i in range(200)]), y
        )
    table.loc[3, "region"] = None
    with pytest.raises(ValueError, match="'region' has missing values"):
        SELECTORS[method]("gaussian", None).fit(table, y)


@pytest.mark.parametrize("score", ["bic", "level", "deviance"])
def test_a_rare_text_level_may_be_absent_from_a_fold(score):
    raw, rng = raw_data(20, 400)
    table = original_table(raw)
    y = respond("poisson", raw, rng)
    table.loc[:2, "region"] = "rare"  # Only in the first, unshuffled fold.
    selector = LassoFeatureSelection("poisson", score=score, n_jobs=1).fit(table, y)
    assert "region" in selector.selected_groups_


def test_predictions_need_known_levels_but_selection_does_not():
    raw, rng = raw_data(21)
    table = original_table(raw)
    y = respond("poisson", raw, rng)
    model = EnetGLM("poisson", alpha=0, L1_wt=1.0).fit(table, y)
    encoded, _ = encode(raw)
    expected = reference_fit(encoded, y, list(encoded), sm.families.Poisson())
    assert_allclose(model.predict(table), expected.fittedvalues, rtol=1e-6)
    # A few rows contain few levels, in another column order.
    few = table.iloc[:2, ::-1]
    assert_allclose(model.predict(few), expected.fittedvalues[:2], rtol=1e-6)
    assert_allclose(model.score(table, y), -expected.deviance)
    later = table.assign(region="new")
    with pytest.raises(ValueError, match="'region' has the level 'new'"):
        model.predict(later)
    for make in SELECTORS.values():
        selector = make("poisson", None).fit(table, y)
        assert (selector.transform(later)["region"] == "new").all()


@pytest.mark.parametrize("groups", [None, {"code": ["code_2", "code_3"]}])
@pytest.mark.parametrize("dtype", [bool, "boolean"])
def test_boolean_columns_are_numbers(dtype, groups):
    # The default output of pandas.get_dummies, next to integers.
    rng = np.random.default_rng(0)
    code = pd.Series(rng.integers(1, 4, 400))
    table = pd.get_dummies(code, prefix="code", drop_first=True).astype(dtype)
    table["count"] = rng.integers(0, 5, 400)
    y = 1.5 * (code == 3) + rng.normal(size=400)
    fits = [
        LassoFeatureSelection(n_jobs=1, groups=groups).fit(X, y)
        for X in (table, table.astype(float))
    ]
    assert "code_3" in fits[0].selected_features_
    assert list(fits[0].selected_features_) == list(fits[1].selected_features_)
    predictions = [
        fit.best_estimator_.predict(X)
        for fit, X in zip(fits, (table, table.astype(float)), strict=True)
    ]
    assert_allclose(*predictions)


def test_cross_validation_helper_keeps_the_levels_of_an_array():
    raw, rng = raw_data(22, 300)
    table = original_table(raw)
    y = respond("gaussian", raw, rng)
    table.loc[:2, "region"] = "rare"  # Only in the first, unshuffled fold.
    model = EnetGLM(alpha=0.01, L1_wt=1.0)
    scores = weighted_cross_val_score(
        model, table.to_numpy(dtype=object), y, cv=3, n_jobs=1
    )
    expected = weighted_cross_val_score(model, table, y, cv=3, n_jobs=1)
    assert_allclose(scores, expected)


def test_ties_between_similar_labels_do_not_depend_on_order():
    # 1 and "1" give the same encoded names.
    rng = np.random.default_rng(0)
    level = rng.choice(list("abc"), 300)
    y = 1.0 * (level == "a") + rng.normal(size=300)
    table = pd.DataFrame({1: level, "1": level})
    first = StepwiseFeatureSelection().fit(table, y).selected_groups_
    second = StepwiseFeatureSelection().fit(table.iloc[:, ::-1], y).selected_groups_
    assert len(first) == 1
    assert type(first[0]) is type(second[0])


def test_direct_fits_reject_identifiers_but_folds_do_not():
    raw, rng = raw_data(23, 200)
    table = original_table(raw)
    y = respond("gaussian", raw, rng)
    model = EnetGLM(alpha=0.05, L1_wt=1.0)
    for dtype in (object, "category"):
        policy = pd.Series([f"p{i}" for i in range(200)], dtype=dtype)
        with pytest.raises(ValueError, match="'policy' has 200 levels"):
            model.fit(table.assign(policy=policy), y)
        with pytest.raises(ValueError, match="'policy' has 200 levels"):
            weighted_cross_val_score(model, table.assign(policy=policy), y, n_jobs=1)
        # Accepted for 200 rows, although a fold has too few rows for it.
        table["garage"] = pd.Series([f"g{i % 95}" for i in range(200)], dtype=dtype)
        assert len(weighted_cross_val_score(model, table, y, n_jobs=1)) == 5


@pytest.mark.parametrize("intercept", [True, False])
def test_prediction_of_a_declared_level_without_training_rows(intercept):
    rng = np.random.default_rng(0)
    level = pd.Series(rng.choice(["a", "b"], 200))
    y = 3.0 + (level == "a") + rng.normal(size=200)
    table = pd.DataFrame({"level": pd.Categorical(level, categories=["a", "b", "c"])})
    model = EnetGLM(alpha=0, L1_wt=1.0, fit_intercept=intercept).fit(table, y)
    absent = pd.DataFrame({"level": pd.Categorical(["c"], categories=["a", "b", "c"])})
    expected = y[level == "b"].mean() if intercept else 0.0
    assert_allclose(model.predict(absent), expected, atol=1e-8)


def test_encoded_names_cannot_collide_with_input_columns():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"a": rng.choice(["b", "c"], 300)})
    table["a[b]"] = rng.normal(size=300)
    y = 2.0 * table["a[b]"] + rng.normal(size=300)
    model = EnetGLM(alpha=0.5, L1_wt=1.0).fit(table, y)
    assert list(model.selected_groups_) == ["a[b]"]
    assert len(set(model.design_feature_names_)) == 4
    selector = LassoFeatureSelection(n_jobs=1).fit(table, y)
    assert "a[b]" in selector.selected_groups_
    assert list(selector.transform(table)) == list(selector.selected_groups_)


def test_categorical_columns_need_the_group_lasso():
    raw, rng = raw_data(n=100)
    with pytest.raises(ValueError, match="so do text and categorical columns"):
        EnetGLM(alpha=0.1, L1_wt=0.5).fit(
            original_table(raw), respond("gaussian", raw, rng)
        )


# --------------------------------------------------------------------------- Patsy
def patsy_data(n=400):
    raw, rng = raw_data(13, n)
    frame = pd.DataFrame(raw).drop(columns="brand")
    frame["region"] = pd.Categorical(frame.region, categories=list("abcd"))
    y = 2.0 * (raw["region"] == "c") + raw["x"] ** 2 + rng.normal(size=n)
    return frame, y


@pytest.mark.parametrize("method", list(SELECTORS))
def test_infer_reads_one_variable_per_patsy_term(method):
    frame, y = patsy_data()
    formula = "C(region) + bs(x, df=4) + z + noise"
    pipe = make_pipeline(
        PatsyTransformer(formula), SELECTORS[method]("gaussian", "infer")
    ).set_output(transform="pandas")
    pipe.fit(frame, y)
    selector = pipe[-1]
    assert list(selector.groups_) == ["C(region)", "bs(x, df=4)", "z", "noise"]
    assert len(selector.groups_["bs(x, df=4)"]) == 4
    assert list(selector.selected_groups_) == ["C(region)", "bs(x, df=4)"]
    out = pipe.transform(frame)
    assert out.shape[1] == 1 + 3 + 4  # Patsy's intercept is kept.


@pytest.mark.parametrize("method", list(SELECTORS))
def test_infer_works_when_a_fold_lacks_a_declared_level(method):
    frame, y = patsy_data()
    for missing in ("d", "a"):  # A plain level, then the reference level.
        rows = (frame.region != missing).to_numpy()
        pipe = make_pipeline(
            PatsyTransformer("C(region) + z"), SELECTORS[method]("gaussian", "infer")
        )
        pipe.fit(frame[rows], y[rows])
        assert "C(region)" in pipe[-1].selected_groups_
        assert len(pipe[-1].groups_["C(region)"]) == 3
        assert len(pipe.transform(frame)) == len(frame)


def test_infer_works_in_a_grid_search():
    frame, y = patsy_data()
    pipe = make_pipeline(
        PatsyTransformer(
            "C(region) + bs(x, df=4, lower_bound=-6, upper_bound=6) + noise"
        ),
        StepwiseFeatureSelection(groups="infer"),
        LinearRegression(),
    )
    search = GridSearchCV(
        pipe,
        {"stepwisefeatureselection__level": [1e-12, 0.05]},
        cv=3,
        error_score="raise",
    ).fit(frame, y)
    assert search.best_score_ > 0.5


def test_infer_rejects_stale_metadata_and_interactions():
    frame, y = patsy_data()
    design = PatsyTransformer("C(region) + z").fit_transform(frame)
    selector = StepwiseFeatureSelection(groups="infer")
    selector.fit(design, y)
    del design["z"]  # Keeps the metadata of the complete design.
    with pytest.raises(ValueError, match="does not match the columns"):
        selector.fit(design, y)
    crossed = PatsyTransformer("C(region) * z").fit_transform(frame)
    with pytest.raises(ValueError, match="does not support the interaction"):
        selector.fit(crossed, y)


def test_infer_works_in_the_cross_validation_helper():
    frame, y = patsy_data()
    design = PatsyTransformer("C(region) + z").fit_transform(frame)
    weights = np.where(np.arange(len(y)) < 390, 1.0, 0.0)
    model = EnetGLM(alpha=0.01, L1_wt=1.0, groups="infer")
    scores = weighted_cross_val_score(model, design, y, weights, cv=3, n_jobs=1)
    groups = {"C(region)": [c for c in design if c.startswith("C(region)")]}
    model.set_params(groups=groups)
    expected = weighted_cross_val_score(model, design, y, weights, cv=3, n_jobs=1)
    assert_allclose(scores, expected)
