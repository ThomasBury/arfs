"""GLMs whose link can give means outside the range of the family."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose
from scipy.optimize import minimize

from arfs.feature_selection.lasso import (
    EnetGLM,
    LassoFeatureSelection,
    _grouped_design,
    grid_search_cv,
)

LINKS = {None: lambda eta: 1 / eta, "identity": lambda eta: eta}


def gamma_data(seed, n=100, k=4):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, k)), columns=list("abcdef")[:k])
    mean = np.exp(0.6 * X.a.to_numpy() - 0.3 * X.b.to_numpy())
    return X, mean * rng.gamma(1, 1, n) + 1e-3


def best_deviance(X, y, link, weights, start):
    """Smallest Gamma deviance, by a general optimizer that rejects bad means."""
    exog = np.column_stack([np.ones(len(X)), X])

    def deviance(coef):
        with np.errstate(all="ignore"):
            mean = LINKS[link](exog @ coef)
        if not (np.isfinite(mean).all() and (mean > 0).all()):
            return np.inf
        return 2 * np.sum(weights * (y / mean - 1 - np.log(y / mean)))

    options = {"maxiter": 20_000, "maxfev": 20_000, "xatol": 1e-9, "fatol": 1e-9}
    return minimize(deviance, start, method="Nelder-Mead", options=options).fun


@pytest.mark.parametrize("link", list(LINKS))
def test_gamma_refits_are_valid_and_optimal(link):
    for seed in range(10):
        X, y = gamma_data(seed, n=60)
        weights = np.random.default_rng(seed).uniform(0.5, 2, 60)
        model = EnetGLM("gamma", link, alpha=0.05, L1_wt=1.0).fit(X, y, weights)
        assert (model.predict(X) > 0).all()
        assert model.result.refit_converged
        kept = X.loc[:, model.coef_[1:] != 0]
        mean = np.average(y, weights=weights)
        start = np.r_[mean if link else 1 / mean, np.zeros(kept.shape[1])]
        best = best_deviance(kept, y, link, weights, start)
        assert_allclose(model.deviance_, best, rtol=1e-6)


@pytest.mark.parametrize("seed", [15, 18, 37])
def test_the_refit_does_not_step_back_and_forth_across_the_optimum(seed):
    # Full steps overshoot here, and each lowers the deviance only slightly.
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    mean = np.exp(0.5 * X.a.to_numpy() - 0.3 * X.b.to_numpy())
    y = mean * rng.gamma(1, 1, 200) + 1e-3
    design = _grouped_design(X, y, None, {}, "gamma", "identity", True, 1.5)
    assert design.refit(tuple(design.candidates)) is not None
    model = EnetGLM("gamma", "identity", alpha=0.01, L1_wt=1.0).fit(X, y)
    assert (model.predict(X) > 0).all()


@pytest.mark.parametrize("link", list(LINKS))
@pytest.mark.parametrize("l1_wt", [1.0, 0.4])
def test_gamma_selection_solves_the_penalized_problem(link, l1_wt):
    for seed in range(5):
        X, y = gamma_data(seed)
        Z = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
        design = _grouped_design(X, y, None, {}, "gamma", link, True, 1.5)
        alpha = 0.2 * design.alpha_max()
        raw, converged = design.solve_group_lasso(alpha, l1_wt)
        assert converged
        # One column per variable: the basis is the standardized column or its opposite.
        signs = np.sign(np.sum(design.matrix[:, 1:] * Z, axis=0))
        coef = raw[1:] * signs
        eta = raw[0] + Z @ coef
        mean = LINKS[link](eta)
        # Derivative of the Gamma loss y / mean + log(mean) in the predictor.
        slope = y - 1 / eta if link is None else 1 / mean - y / mean**2
        gradient = Z.T @ slope / len(y)
        active = coef != 0
        assert active.any()
        assert_allclose(slope.mean(), 0, atol=1e-5)
        expected = -alpha * (l1_wt * np.sign(coef) + (1 - l1_wt) * coef)
        assert_allclose(gradient[active], expected[active], atol=1e-5)
        assert (np.abs(gradient[~active]) <= alpha * l1_wt + 1e-5).all()
        model = EnetGLM("gamma", link, alpha=alpha, L1_wt=l1_wt).fit(X, y)
        assert ((model.coef_[1:] != 0) == active).all()


@pytest.mark.parametrize("l1_wt", [1.0, 0.3])
@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_the_solver_matches_the_backend_where_both_apply(family, l1_wt):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    eta = 0.4 * X.a.to_numpy() - 0.2 * X.b.to_numpy()
    y = rng.poisson(np.exp(eta)) if family == "poisson" else eta + rng.normal(size=300)
    Z = (X - X.mean()) / X.std(ddof=0)
    design = _grouped_design(X, y, None, {}, family, None, True, 1.5)
    alpha = np.array([0.1, 0.02, 0.0, 0.3])
    raw, _ = design.solve_group_lasso(alpha, l1_wt)
    signs = np.sign(np.sum(design.matrix[:, 1:] * Z.to_numpy(), axis=0))
    objective = {"gaussian": sm.families.Gaussian(), "poisson": sm.families.Poisson()}
    backend = sm.GLM(y, sm.add_constant(Z), family=objective[family]).fit_regularized(
        alpha=np.r_[0.0, alpha], L1_wt=l1_wt, cnvrg_tol=1e-10
    )
    assert_allclose(raw[1:] * signs, backend.params[1:], atol=1e-5)
    assert 2 in design.group_lasso(alpha, l1_wt)[0]  # It has no penalty.


def test_impossible_predictions_get_the_worst_score():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    y = np.array([1.0, 0.52, 0.33, 0.26])  # Close to 1 / (1 + a).
    model = EnetGLM("gamma", alpha=0, L1_wt=1.0).fit(X, y)
    assert np.isfinite(model.score(X, y))
    later = pd.DataFrame({"a": [1.0, -1.5]})
    assert model.predict(later)[1] < 0
    assert model.score(later, [0.5, 1.0]) == -np.inf


@pytest.mark.parametrize("score", ["bic", "aic", "deviance"])
@pytest.mark.parametrize("link", list(LINKS))
def test_gamma_search_selects_the_signal(link, score):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(size=(600, 4)), columns=list("abcd"))
    eta = 1 + 2 * X.b.to_numpy()
    y = (eta if link else 1 / eta) * rng.gamma(4, 0.25, 600)
    selector = LassoFeatureSelection("gamma", link, score=score, n_jobs=1).fit(X, y)
    assert "b" in selector.selected_features_
    if score == "bic":
        assert list(selector.selected_features_) == ["b"]
    assert (selector.best_estimator_.predict(X) > 0).all()


def test_a_fold_with_impossible_predictions_does_not_stop_the_search(monkeypatch):
    X, y = gamma_data(0, n=80)
    scores = iter([-np.inf, -3.0, -2.0])
    monkeypatch.setattr(
        "arfs.feature_selection.lasso.weighted_cross_val_score",
        lambda *args, **kwargs: [-1.0, next(scores)],
    )
    search = {"family": "gamma", "score": "deviance", "n_iterations": 3}
    best = grid_search_cv(X, y, **search)
    assert_allclose(
        best.alpha,
        _grouped_design(X, y, None, {}, "gamma", None, True, 1.5).alpha_max(),
    )
    scores = iter([-np.inf] * 3)
    with pytest.raises(ValueError, match="Every penalty gives held-out predictions"):
        grid_search_cv(X, y, **search)


def test_gamma_without_intercept_starts_from_a_valid_fit():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0.5, 2, size=(300, 3)), columns=list("abc"))
    y = rng.gamma(4, 1 / (4 * (X.a + 0.5 * X.b).to_numpy()))
    for alpha in (0, 0.001, 0.05):
        model = EnetGLM("gamma", alpha=alpha, L1_wt=1.0, fit_intercept=False).fit(X, y)
        assert (model.predict(X) > 0).all()
        assert model.coef_[0] > 0


@pytest.mark.parametrize("link", list(LINKS))
@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_large_penalty_does_not_loosen_the_others(link, unit):
    # Without an intercept, the solver starts from the unpenalized fit.
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0.5, 2, size=(300, 4)), columns=list("abcd"))
    eta = (X.a + 0.5 * X.b).to_numpy()
    y = (eta if link else 1 / eta) * rng.gamma(4, 0.25, 300)
    weights = np.full(300, unit)
    fits = []
    for extra, columns in ((1e6, list("abcd")), (None, list("abc"))):
        design = _grouped_design(X[columns], y, weights, {}, "gamma", link, False, 1.5)
        alpha = unit * np.array([0.05, 0.05, 0.05] + ([extra] if extra else []))
        coef, converged = design.solve_group_lasso(alpha)
        assert converged
        fits.append(np.abs(coef[:3]))
        assert not coef[3:].any()
    assert_allclose(*fits, atol=1e-4)


def test_zero_penalty_keeps_every_column_whatever_the_unit_of_the_weights():
    X, y = gamma_data(2)
    X["zero"] = 0.0
    for unit in (1e-12, 1.0, 1e6):
        model = EnetGLM("gamma", alpha=0, L1_wt=1.0).fit(X, y, np.full(len(y), unit))
        assert (model.coef_ != 0).tolist() == [True] * 5 + [False]


def test_gamma_vector_penalties():
    X, y = gamma_data(1)
    model = EnetGLM("gamma", alpha=[0, 9, 9, 0, 9], L1_wt=1.0).fit(X, y)
    assert (model.coef_ != 0).tolist() == [True, False, False, True, False]
    with pytest.raises(ValueError, match="penalty of the intercept must be zero"):
        EnetGLM("gamma", alpha=[1, 1, 1, 1, 1], L1_wt=1.0).fit(X, y)
