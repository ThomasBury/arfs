"""LassoFeatureSelection Submodule

This module provides LASSO-based feature selection, specifically designed for use with Generalized Linear Models (GLM).
The Lasso Regularized GLM introduces an L1 regularization penalty (Lasso regularization),
encouraging some coefficients to become exactly zero during the model fitting process.
This regularization effectively removes irrelevant features from the model, making it a
powerful tool for feature selection, particularly in datasets with numerous variables.

Module Structure:
-----------------
- `EnetGLM`: class serves as a scikit-learn wrapper for the regularized statsmodels GLM, providing seamless integration with scikit-learn's ecosystem.
- `weighted_cross_val_score`: function allows users to pass weights to the model and define a custom scoring metric.
- `grid_search_cv`: function performs a weighted LASSO grid search to find the best Lasso parameter for the model.
- `LassoFeatureSelection`: class is the core feature selection class, estimating the Lasso parameter through
    the grid search process, enabling efficient and effective feature selection.

With this submodule, users can easily leverage Lasso Regularized GLMs and conduct feature selection,
improving model performance and interpretability in various datasets.
"""

import warnings
from numbers import Real
from typing import Optional, Union

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.base import (
    BaseEstimator,
    RegressorMixin,
    TransformerMixin,
    clone,
    is_classifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import check_cv
from sklearn.utils.validation import check_is_fitted

from ..utils import (
    exact_column_labels,
    same_labels,
    validate_sample_weight,
    validate_target,
)
from ._glm_groups import (
    GroupedDesign,
    category_levels,
    check_level,
    check_level_counts,
    encode,
    encode_training,
    independent_columns,
    infer_groups,
    leaves_range,
    resolve_variables,
    text_as_categories,
    valid_mean,
)


def _glm_frame(X):
    if not isinstance(X, pd.DataFrame):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be two-dimensional.")
        X = pd.DataFrame(X, columns=[f"pred_{i}" for i in range(X.shape[1])])
    if not X.columns.is_unique:
        raise ValueError("X must not contain duplicate columns.")
    return exact_column_labels(X)


def _positive_weight_rows(X, y, sample_weight):
    if sample_weight is not None and np.any(sample_weight == 0):
        keep = sample_weight > 0
        X = X.iloc[keep] if isinstance(X, pd.DataFrame) else np.asarray(X)[keep]
        return X, np.asarray(y)[keep], sample_weight[keep]
    return X, y, sample_weight


def _with_intercept(X, fit_intercept):
    """Return the design and the name of a generated intercept, or None."""
    if not fit_intercept:
        return X, None
    design = sm.add_constant(X, has_constant="skip")
    if design.shape[1] == X.shape[1]:
        return design, None
    added_intercept = "Intercept"
    suffix = 1
    while added_intercept in X.columns:
        added_intercept = f"Intercept_{suffix}"
        suffix += 1
    design.columns = [added_intercept, *X.columns]
    return design, added_intercept


def _standardize(design, sample_weight=None):
    """Standardize varying columns for the penalized step.

    Returns the standardized values and the position of the intercept: the
    first nonzero constant column, or None. With an intercept, varying columns
    are centered and scaled to unit weighted standard deviation; without one
    they are only scaled to unit weighted root mean square, so the model keeps
    no intercept. Constant columns are left as they are.
    """
    values = design.to_numpy(dtype=float)
    constant = np.ptp(values, axis=0) == 0
    nonzero_constant = np.flatnonzero(constant & (values[0] != 0))
    intercept = int(nonzero_constant[0]) if len(nonzero_constant) else None
    center = (
        np.average(values, weights=sample_weight, axis=0)
        if intercept is not None
        else np.zeros(values.shape[1])
    )
    center = np.where(constant, 0.0, center)
    spread = np.sqrt(np.average((values - center) ** 2, weights=sample_weight, axis=0))
    spread = np.where(constant, 1.0, spread)
    return (values - center) / spread, intercept


def _refit_support(model, support, converged, solution=None):
    """Unpenalized refit of ``support``, embedded as statsmodels' refit=True does.

    Mirrors ``statsmodels.base.elastic_net.fit_elasticnet`` (0.14 and 0.15):
    full-length parameters with zeros for dropped columns, the reduced
    covariance embedded, degrees of freedom from the refit size, and the
    ``mu`` and ``scale`` side effects of ``GLM.fit_regularized``. The iteration
    count is the refit's: the penalized step does not report its own.

    ``solution`` is the linear predictor of a converged solution. A single
    iteration then starts there, for the statistics, in an orthogonal basis of the
    columns, which must be independent, and the result is mapped back. Column
    scales and near copies do not disturb it. More iterations could drift away,
    because nothing keeps them within the range of the family.
    """
    k_exog = model.exog.shape[1]
    columns = np.flatnonzero(support)
    params = np.zeros(k_exog)
    cov = np.zeros((k_exog, k_exog))
    init_args = {key: getattr(model, key, None) for key in model._init_keys}
    start = back = None
    if len(columns):
        exog = model.exog[:, columns]
        if solution is not None:
            size = np.linalg.norm(exog, axis=0)
            triangle = np.linalg.qr(exog / size, mode="r")
            back = np.linalg.inv(triangle) / size[:, None]
            exog = exog @ back
            start = np.linalg.lstsq(exog, solution, rcond=None)[0]
            if np.allclose(model.family.link.inverse(exog @ start), model.endog):
                start = None  # A perfect fit has no dispersion to start from.
        reduced = model.__class__(model.endog, exog, **init_args).fit(
            start_params=start, maxiter=100 if start is None else 1
        )
        params[columns] = reduced.params if back is None else back @ reduced.params
        reduced_cov = reduced.normalized_cov_params
        cov[np.ix_(columns, columns)] = (
            reduced_cov if back is None else back @ reduced_cov @ back.T
        )
    else:
        # As statsmodels does, fit one column without iterating to get the results class.
        reduced = model.__class__(model.endog, model.exog[:, 0], **init_args).fit(
            maxiter=0
        )
    results_class = type(getattr(reduced, "_results", reduced))
    df_model, df_resid = model.df_model, model.df_resid
    model.df_model = len(columns)
    model.df_resid = model.nobs - model.df_model
    try:
        result = results_class(
            model, params, cov, scale=getattr(reduced, "scale", 1.0)
        )
    finally:
        model.df_model, model.df_resid = df_model, df_resid
    result.regularized = True
    result.converged = converged
    result.refit_converged = bool(
        len(columns) == 0 or start is not None or reduced.converged
    )
    result.method = "elastic_net"
    result.fit_history = {"iteration": reduced.fit_history["iteration"]}
    model.mu = model.predict(params)
    model.scale = model.estimate_scale(model.mu)
    return result


def _alpha_grid(
    X,
    y,
    sample_weight,
    family,
    link,
    fit_intercept,
    n_iterations,
    tweedie_power=1.5,
):
    """Lasso penalties from alpha_max / 1000 to alpha_max, ascending.

    alpha_max is the smallest penalty that keeps every standardized coefficient
    at zero, from the score of the intercept-only model; it needs an intercept.
    Without one, or if it is not finite and positive, use logspace(-3, 3).
    """
    design, _ = _with_intercept(X, fit_intercept)
    standardized, intercept = _standardize(design, sample_weight)
    if intercept is not None:
        objective = _map_family_link(family, link, tweedie_power)
        model = sm.GLM(y, standardized, var_weights=sample_weight, family=objective)
        null = np.zeros(standardized.shape[1])
        # Any link: the intercept-only MLE has mean equal to the weighted mean of y.
        null[intercept] = (
            objective.link(np.average(y, weights=sample_weight))
            / standardized[0, intercept]
        )
        with np.errstate(all="ignore"):
            score = np.abs(model.score(null, scale=1.0))
        score[intercept] = 0.0
        alpha_max = score.max() / model.nobs
        return _penalty_grid(alpha_max, n_iterations)
    return _penalty_grid(np.nan, n_iterations)


def _penalty_grid(alpha_max, n_iterations):
    if np.isfinite(alpha_max) and alpha_max > 0:
        return alpha_max * np.logspace(-3, 0, n_iterations)
    return np.logspace(-3, 3, n_iterations)


def _infers(groups):
    return isinstance(groups, str) and groups == "infer"


def _grouped_design(X, y, sample_weight, groups, family, link, fit_intercept, power):
    """Design whose variables are the groups, for rows of positive weight."""
    encoded, origin, _ = encode_training(X)
    design, added_intercept = _with_intercept(encoded, fit_intercept)
    _, intercept = _standardize(design, sample_weight)
    return GroupedDesign.build(
        design,
        int(added_intercept is not None),
        X.columns,
        origin,
        resolve_variables(X, X.columns, groups),
        y,
        sample_weight,
        _map_family_link(family, link, power),
        intercept,
    )


def _map_family_link(
    family: str = "gaussian", link: Optional[str] = None, tweedie_power: float = 1.5
):
    family_mapping = {
        "gaussian": sm.families.Gaussian,
        "binomial": sm.families.Binomial,
        "poisson": sm.families.Poisson,
        "gamma": sm.families.Gamma,
        "negativebinomial": sm.families.NegativeBinomial,
        "tweedie": sm.families.Tweedie,
    }
    link_mapping = {
        "identity": sm.genmod.families.links.Identity(),
        "log": sm.genmod.families.links.Log(),
        "logit": sm.genmod.families.links.Logit(),
        "probit": sm.genmod.families.links.Probit(),
        "cloglog": sm.genmod.families.links.CLogLog(),
        "inverse_squared": sm.genmod.families.links.InverseSquared(),
    }
    options = {}
    if family == "tweedie":
        if not isinstance(tweedie_power, Real) or not 1 <= tweedie_power <= 2:
            raise ValueError("tweedie_power must be a number from 1 to 2.")
        options["var_power"] = float(tweedie_power)
    if link is not None:
        options["link"] = link_mapping[link]
    return family_mapping[family](**options)


def _pearson_dispersion(fit):
    """Pearson dispersion of a fit, or NaN if it is not a usable reference.

    The refit must have converged and leave at least half of the rows as residual
    degrees of freedom: a nearly saturated fit gives an unstable estimate.
    """
    if not fit.result.refit_converged or 2 * fit.n_params_ > fit.model.nobs:
        return np.nan
    # Not result.scale: without selected columns, it belongs to another model.
    dispersion = fit.pearson_chi2_ / (fit.model.nobs - fit.n_params_)
    return dispersion if np.isfinite(dispersion) and dispersion > 0 else np.nan


def _common_dispersion_criterion(deviances, n_params, dispersions, price):
    """AIC or BIC of Gamma and Tweedie fits, listed from the smallest penalty up.

    ``price`` is the cost of one parameter.

    Their log-likelihood depends on the dispersion. If each fit used its own
    estimate, a better mean model could get a worse criterion. All fits therefore
    share the first usable Pearson dispersion, from the least penalized fit.
    """
    usable = [value for value in dispersions if not np.isnan(value)]
    dispersion = usable[0] if usable else np.nan
    return np.asarray(deviances) / dispersion + price * np.asarray(n_params)


class EnetGLM(RegressorMixin, BaseEstimator):
    """
    Elastic-net variable selection followed by an unpenalized GLM refit.

    The penalty chooses nonzero coefficients of the standardized design, so
    the selection does not depend on the units of a column or, with an
    intercept, on its location. The intercept is not penalized. Returned coefficients and predictions use an
    unpenalized refit of the chosen columns and the intercept on the original
    design. Summary statistics use the selection data and do not provide valid
    post-selection inference.
    Zero-weight rows are omitted before fitting and scoring, after response
    and weight validation. AIC/BIC count the rank of selected mean parameters,
    excluding dispersion, and use the retained observation count. Variance-
    weighted fixed-scale families have a quasi-likelihood interpretation;
    finite information criteria do not establish calibrated model selection.

    Parameters
    ----------
    family : str, (default="gaussian")
        The distributional assumption of the model. It can be any of the statsmodels distribution:
        "gaussian", "binomial", "poisson", "gamma", "negativebinomial", "tweedie"
    link : str, optional
        the GLM link function. It can be any of the: "identity", "log", "logit", "probit", "cloglog", "inverse_squared"
    alpha : float or array-like, optional (default=0.0)
        Penalty strength, not the mixing fraction, on standardized coefficients:
        with an intercept, varying columns are centered and scaled to unit
        weighted standard deviation; without one they are scaled to unit
        weighted root mean square. The intercept (the generated column, or the
        first nonzero constant column) is not penalized. Zero uses a tiny
        positive penalty (1e-9) on the other columns, which keeps all-zero
        columns at zero. With groups, for Gamma without a log link,
        and for ``link="inverse_squared"``, zero means no penalty: every column
        that is not all zero is kept. A vector gives one penalty per design column, the
        intercept included, and is used as given.
    L1_wt : float, optional (default=1e-6)
        L1 fraction of the selection penalty, with 0 < L1_wt <= 1.
        One selects using lasso; smaller values mix L1 and L2 penalties before
        refitting. Returned coefficients do not retain ridge shrinkage. Pure
        ridge (zero) is unsupported because its backend result lacks refit
        statistics required by this wrapper.
    fit_intercept : bool, optional (default=True)
        Add an intercept only when training inputs have no nonzero constant.
        Supplied columns, including constants, are always preserved. The fitted
        design governs prediction; named inputs are aligned to training names,
        while arrays must have the fitted input width and order.
    tweedie_power : float, optional (default=1.5)
        Variance power of the Tweedie family, from 1 to 2. Other families
        ignore it. Between 1 and 2 the response can be zero or positive, as
        for pure premiums; 1 gives Poisson variance and 2 gives Gamma variance.
    groups : None, "infer" or mapping, optional (default=None)
        None penalizes each column, unless ``X`` has text or categorical columns:
        each of them is then one variable, encoded internally. A mapping from variable names to column
        labels, or "infer" for the Patsy terms of ``X``, uses the group lasso:
        all columns of a variable are kept or dropped together. It minimizes
        -loglike / n + alpha * sum(sqrt(rank) * norm(coef)) at unit scale, in an
        orthonormal basis of each variable, so the result does not depend on how
        a categorical variable is coded. It needs ``L1_wt=1`` and a single
        ``alpha``. Columns that the mapping does not list are variables of their
        own. In the refit, a column of a kept variable that repeats earlier
        columns gets a zero coefficient, like a reference level.

    Attributes
    ----------
    feature_names_in_ : ndarray
        Original input names; arrays receive names pred_0, pred_1, etc.
    n_features_in_ : int
        Number of original input columns.
    design_feature_names_ : ndarray
        Actual coefficient names, including an automatically added intercept.
    added_intercept_ : str or None
        Name of the generated column, or None when none was added. The name
        is Intercept, with a numbered suffix if an input already uses it.
    n_params_ : int
        Rank of the selected design, the intercept included.
    aic_, bic_ : float
        Information criteria of this fit, with its own dispersion estimate. For
        Gamma and Tweedie, do not compare them between models:
        ``grid_search_cv`` compares deviances on one common dispersion.
    groups_ : dict
        Column labels of each variable, without the intercept. Set only with
        ``groups``.
    selected_groups_ : ndarray
        Selected variables, in input order. Set only with ``groups``.
    """

    def __init__(
        self,
        family: str = "gaussian",
        link: Optional[str] = None,
        alpha: float = 0.0,
        L1_wt: float = 1e-6,
        fit_intercept: bool = True,
        tweedie_power: float = 1.5,
        *,
        groups=None,
    ):
        """
        Initialize self.

        Parameters
        ----------
        family :
            The distributional assumption of the model.
        link:
            the GLM link function
        alpha :
            The penalty weight on standardized coefficients. A scalar applies
            to every column but the intercept. A vector must have one value per
            design column, the intercept included.
        L1_wt :
            L1 fraction of the selection penalty, with 0 < L1_wt <= 1.
            The surviving columns are then refit without regularization.

        fit_intercept :
            Add an intercept only if no nonzero constant was supplied.
        tweedie_power :
            Variance power of the Tweedie family.
        groups :
            Columns of each variable, for the group lasso.
        """
        self.family = family
        self.link = link
        self.alpha = alpha
        self.L1_wt = L1_wt
        self.model = None
        self.result = None
        self.fit_intercept = fit_intercept
        self.tweedie_power = tweedie_power
        self.groups = groups

    _check_level_counts = True

    def fit(
        self,
        X: pd.DataFrame,
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[Union[np.ndarray, pd.Series]] = None,
    ):
        """
        Fit using the current family/link parameters and record one design.

        Notes
        -----
        For Poisson rates with a log link, positive exposure as a variance
        weight gives corresponding coefficient estimates and prediction loss
        to counts with log-exposure as an offset. This equivalence does not
        extend to arbitrary family/weight combinations. Fixed-scale variance-
        weighted likelihoods have a quasi-likelihood interpretation; ordinary
        likelihood-based significance claims are not justified by finite BIC.
        Zero-weight rows do not determine the design, penalty scaling or
        likelihood observation count. Positive weights are not normalized.

        Parameters
        ----------
        X :
            array-like, shape (n_samples, n_features)
            The input data.
        y :
            array-like, shape (n_samples,)
            The target values.
        sample_weight : array-like, shape (n_samples,), optional (default=None)
            Sample weights.

        Returns
        -------
        self : object
            Returns self.
        """

        if not 0 < self.L1_wt <= 1:
            raise ValueError("L1_wt must satisfy 0 < L1_wt <= 1 for an unpenalized refit.")

        y = validate_target(y, len(X)).to_numpy()
        sample_weight = validate_sample_weight(sample_weight, len(X))
        X = _glm_frame(X)
        # Before any copy of X, which would lose the metadata of Patsy.
        groups = infer_groups(X) if _infers(self.groups) else self.groups
        X, y, sample_weight = _positive_weight_rows(X, y, sample_weight)
        input_names = X.columns.to_numpy(copy=True)
        inputs = text_as_categories(X)
        if self._check_level_counts:
            check_level_counts(inputs)
        X, origin, levels = encode_training(inputs)
        if groups is None and levels:
            groups = {}  # A categorical column is one variable.
        if groups is not None and (self.L1_wt != 1 or np.ndim(self.alpha)):
            raise ValueError(
                "groups needs L1_wt=1 and a single alpha, and so do text and "
                "categorical columns."
            )
        X, added_intercept = _with_intercept(X, self.fit_intercept)
        standardized, intercept = _standardize(X, sample_weight)
        if np.ndim(self.alpha):
            penalty = np.asarray(self.alpha, dtype=float)
            if penalty.shape != (X.shape[1],):
                raise ValueError("A vector alpha needs one value per design column.")
        else:
            # A zero penalty would make the backend's step 0/0 on all-zero columns.
            penalty = np.full(X.shape[1], 1e-9 if self.alpha == 0 else float(self.alpha))
            if intercept is not None:
                penalty[intercept] = 0.0
        if not np.isfinite(penalty).all() or (penalty < 0).any():
            raise ValueError("alpha must be finite and nonnegative.")

        objective = _map_family_link(self.family, self.link, self.tweedie_power)
        own_solver = groups is not None or leaves_range(objective)
        if not own_solver:
            penalized = sm.GLM(
                endog=y,
                exog=standardized,
                var_weights=sample_weight,
                family=objective,
            ).fit_regularized(
                method="elastic_net", alpha=penalty, L1_wt=self.L1_wt, refit=False
            )
            # Unpenalized columns stay in the refit even if their estimate is zero.
            support = (np.asarray(penalized.params) != 0) | (penalty == 0)
            converged = penalized.converged
        else:
            design = _grouped_design(
                inputs,
                y,
                sample_weight,
                {} if groups is None else groups,
                self.family,
                self.link,
                self.fit_intercept,
                self.tweedie_power,
            )
            offset = int(added_intercept is not None)
            strength = self.alpha
            if np.ndim(strength):  # One column per variable.
                if intercept is not None and penalty[intercept]:
                    raise ValueError(
                        "With this link, the penalty of the intercept must be zero."
                    )
                strength = penalty[[offset + columns[0] for columns in design.encoded]]
            chosen, converged = design.group_lasso(strength, self.L1_wt)
            if not converged:
                method = "lasso" if groups is None else "group lasso"
                warnings.warn(
                    f"The {method} did not converge for alpha={self.alpha}.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            support = np.zeros(X.shape[1], dtype=bool)
            if intercept is not None:
                support[intercept] = True
            support[[offset + i for i in design.encoded_columns(chosen)]] = True
        model = sm.GLM(
            endog=y,
            exog=X,
            var_weights=sample_weight,
            family=objective,
        )
        refitted, solution = support.copy(), None
        if own_solver:
            # As for a reference level: redundant columns make the refit unstable.
            refitted[support] = independent_columns(standardized[:, support])
            fit = design.refit(chosen)
            if fit is None:
                raise ValueError(f"The refit for alpha={self.alpha} did not converge.")
            solution = design.predictor(chosen, fit)
        result = _refit_support(
            model, refitted, converged, solution
        )
        if own_solver and not (
            result.refit_converged
            and np.isfinite(design.deviance(model.exog @ result.params))
        ):
            raise ValueError(f"The refit for alpha={self.alpha} did not converge.")
        self.model, self.result, self.objective = model, result, objective
        self.coef_ = self.result.params
        self.bse_ = self.result.bse
        self.deviance_ = self.result.deviance
        self.pseudo_rsquared_ = self.result.pseudo_rsquared()
        selected = np.asarray(self.coef_) != 0
        k_params = np.linalg.matrix_rank(model.exog[:, selected]) if selected.any() else 0
        if groups is not None:
            # A kept column can have a zero estimate, and scales can differ widely.
            k_params = refitted.sum()
            self._support = support
            self._input_support = np.zeros(len(input_names), dtype=bool)
            self._input_support[origin[support[offset:]]] = True
            self.groups_ = design.group_columns(input_names)
            names = [design.names[i] for i in design.input_order(chosen)]
            self.selected_groups_ = pd.Series(names, dtype=object).to_numpy()
        # The backend refit's IC bookkeeping counts an extra parameter and row.
        self.aic_ = -2 * self.result.llf + 2 * k_params
        self.bic_ = -2 * self.result.llf + np.log(model.nobs) * k_params
        self.n_params_ = int(k_params)
        self.pvalues_ = self.result.pvalues
        self.tvalues_ = self.result.tvalues
        self.pearson_chi2_ = self.result.pearson_chi2
        self.feature_names_in_ = input_names
        self.n_features_in_ = len(input_names)
        self.design_feature_names_ = X.columns.to_numpy(copy=True)
        self.added_intercept_ = added_intercept
        self._levels = levels
        return self

    def _align(self, X):
        """Return the input columns of ``X`` in fitted order."""
        check_is_fitted(self, "design_feature_names_")
        named = isinstance(X, pd.DataFrame)
        X = _glm_frame(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the fitted number of input features.")
        if named:
            if not X.columns.isin(self.feature_names_in_).all():
                raise ValueError("X columns must match the fitted input columns.")
            X = X.loc[:, self.feature_names_in_]
        else:
            X.columns = self.feature_names_in_
        return X

    def _prepare_design(self, X):
        X, _ = encode(self._align(X), self._levels)
        if self.added_intercept_ is not None:
            X = X.copy()
            X.insert(0, self.added_intercept_, 1.0)
        return X

    def predict(self, X):
        """
        Predict using the fitted model.

        Parameters
        ----------
        X :
            array-like, shape (n_samples, n_features)
            The input data.

        Returns
        -------
        y : array-like, shape (n_samples,)
            The predicted target values.

        Raises
        ------
        NotFittedError
            If the model has not been fit.
        ValueError
            If input columns are duplicated or differ from the fitted schema.
        """
        X = self._prepare_design(X)
        return self.result.predict(X)

    def get_coef(self):
        """
        Get the estimated coefficients of the fitted model.

        Returns
        -------
        coef_ : array-like, shape (n_features,)
            The estimated coefficients of the fitted model.
        """
        return self.coef_

    def score(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Union[np.ndarray, pd.Series]] = None,
    ):
        """
        Return negative response-scale deviance (higher is better).

        Parameters
        ----------
        X :
            array-like, shape (n_samples, n_features)
            The input data.
        sample_weight : array-like, shape (n_samples,), optional (default=None)
            Sample weights.

        Returns
        -------
        score : float
            Negative total deviance, using variance weights and unit scale. Minus
            infinity if a prediction is outside the range of the family, such as
            a negative mean under the inverse link of Gamma.
        """
        y = validate_target(y, len(X)).to_numpy()
        sample_weight = validate_sample_weight(sample_weight, len(X))
        X, y, sample_weight = _positive_weight_rows(X, y, sample_weight)
        mu = self.predict(X)
        if leaves_range(self.objective) and not valid_mean(self.objective, mu):
            return -np.inf  # The deviance formula is meaningless there.

        var_weights = sample_weight if sample_weight is not None else 1.0
        return -self.objective.deviance(endog=y, mu=mu, var_weights=var_weights)

    def summary(self):
        """
        Print a summary of the fitted model.

        Returns
        -------
        summary : str
            The summary of the fitted model.

        Notes
        -----
        These statistics use the same data as variable selection and do not
        account for that selection; ordinary p-values are not selection-adjusted.
        The backend summary is returned unchanged. Its information criteria
        can differ from the wrapper's rank/count-corrected ``aic_`` and ``bic_``.
        """
        return self.result.summary()


def weighted_cross_val_score(estimator, X, y, sample_weight=None, cv=5, n_jobs=-1):
    """
    Perform cross-validation for a scikit-learn estimator with a score function that requires sample_weight.

    Parameters
    ----------
    estimator : estimator
        The scikit-learn estimator object.
    X : array-like of shape (n_samples, n_features)
        The input features.
    y : array-like of shape (n_samples,)
        The target variable.
    sample_weight : array-like of shape (n_samples,), optional
        The sample weights for each data point. For an EnetGLM argument,
        zero-weight rows are omitted before splitting. Other estimators retain
        their existing zero-weight and positive-fold-mass contracts.
    cv : int, default=5
        The number of cross-validation folds. Classifiers and binomial GLMs
        with discrete targets use stratified folds; other targets use KFold.
    n_jobs:
        the number of processes

    Returns
    -------
    scores : list of length cv
        Each independent clone's validation score, with validation weights
        when supplied. EnetGLM returns negative total deviance per fold.

    """

    validate_target(y, len(X))
    sample_weight = validate_sample_weight(sample_weight, len(X))
    if isinstance(estimator, EnetGLM):
        if _infers(estimator.groups):
            # The folds of X lose the metadata of Patsy.
            estimator = clone(estimator).set_params(groups=infer_groups(X))
        X, y, sample_weight = _positive_weight_rows(X, y, sample_weight)
        X = text_as_categories(_glm_frame(X))
        check_level_counts(X)
    splitter = check_cv(
        cv,
        y,
        classifier=is_classifier(estimator)
        or getattr(estimator, "family", None) == "binomial",
    )

    if not hasattr(estimator, "score") or not callable(estimator.score):
        raise ValueError(
            "The estimator does not have a score method that takes a sample_weight argument."
        )

    with Parallel(n_jobs=n_jobs) as parallel:
        scores = parallel(
            delayed(_fit_and_score)(
                estimator, X, y, train_index, test_index, sample_weight
            )
            for train_index, test_index in splitter.split(X, y)
        )

    return scores


def _fit_and_score(
    estimator: BaseEstimator,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    train_index: np.ndarray,
    test_index: np.ndarray,
    sample_weight: Optional[Union[pd.Series, np.ndarray]] = None,
) -> float:
    """
    Fit and score an estimator on a specified train-test split.

    Parameters
    ----------
    estimator : BaseEstimator
        The estimator object implementing the scikit-learn estimator interface.
    X : Union[pd.DataFrame, np.ndarray]
        The input features, can be either a pandas DataFrame or a numpy array.
    y : Union[pd.Series, np.ndarray]
        The target values, can be either a pandas Series or a numpy array.
    train_index : np.ndarray
        Array of indices representing the training data.
    test_index : np.ndarray
        Array of indices representing the test data.
    sample_weight : Optional[Union[pd.Series, np.ndarray]], default=None
        Sample weights for the chosen estimator, as a pandas Series or NumPy array.

    Returns
    -------
    float
        The score of the estimator on the test data.

    Raises
    ------
    ValueError
        If the input data is not of the correct format.
    """
    y = validate_target(y, len(X)).to_numpy()
    sample_weight = validate_sample_weight(sample_weight, len(X))
    if isinstance(X, pd.DataFrame):
        X_train, X_test = X.iloc[train_index, :], X.iloc[test_index, :]
    else:
        X_train, X_test = X[train_index, :], X[test_index, :]
    y_train, y_test = y[train_index], y[test_index]
    estimator = clone(estimator)
    if isinstance(estimator, EnetGLM):
        # The complete table was checked, and a fold has fewer rows per level.
        estimator._check_level_counts = False

    if sample_weight is not None:
        sample_weight_train = validate_sample_weight(
            sample_weight[train_index], len(train_index)
        )
        sample_weight_test = validate_sample_weight(
            sample_weight[test_index], len(test_index)
        )
        estimator.fit(X_train, y_train, sample_weight=sample_weight_train)
        score = estimator.score(X_test, y_test, sample_weight=sample_weight_test)
    else:
        estimator.fit(X_train, y_train)
        score = estimator.score(X_test, y_test)

    return score


def grid_search_cv(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    sample_weight: Optional[Union[pd.Series, np.ndarray]] = None,
    n_iterations: int = 10,
    family: str = "gaussian",
    link: Optional[str] = None,
    score: str = "bic",
    fit_intercept: bool = True,
    n_jobs: int = -1,
    tweedie_power: float = 1.5,
    *,
    groups=None,
    level: float = 0.05,
    dispersion=None,
) -> EnetGLM:
    """
    Perform grid search cross-validation for an Elastic Net Generalized Linear Model (EnetGLM).

    Parameters
    ----------
    X : Union[pd.DataFrame, np.ndarray]
        The input features, can be either a pandas DataFrame or a numpy array.
    y : Union[pd.Series, np.ndarray]
        The target values, can be either a pandas Series or a numpy array.
    sample_weight : Optional[Union[pd.Series, np.ndarray]], default=None
        Variance weights, as a pandas Series or NumPy array. Zero-weight rows
        are omitted before fitting or forming validation folds.
    n_iterations : int, default=10
        Number of penalties, log-spaced from alpha_max / 1000 to alpha_max,
        where alpha_max is the smallest penalty that keeps every standardized
        coefficient at zero. Designs without an intercept use logspace(-3, 3).
    family : str, default="gaussian"
        The family of the GLM. Options: "gaussian", "poisson", "gamma", "negativebinomial", "binomial", "tweedie".
    link : str, optional
        the GLM link function. It can be any of the: "identity", "log", "logit", "probit", "cloglog", "inverse_squared"
    score : str, default="bic"
        Options: "bic" and "aic" minimize a training criterion; "deviance"
        minimizes the mean total validation deviance across five folds
        (maximizes negative scores). For Gamma and Tweedie, BIC and AIC are the
        deviance divided by one dispersion, estimated at the smallest penalty,
        plus log(n) or 2 per parameter. "level" needs ``groups``, and minimizes
        the criterion of ``StepwiseFeatureSelection`` over the lasso path.
    fit_intercept : bool, default=True
        Add an intercept when no nonzero training constant exists. Supplied
        columns are preserved.
    n_jobs:
        the number of processes
    tweedie_power : float, default=1.5
        Variance power of the Tweedie family, from 1 to 2.
    groups : None, "infer" or mapping, default=None
        Columns of each variable, for the group lasso (see ``EnetGLM``). The
        largest penalty is then the smallest that keeps every variable out.
    level : float, default=0.05
        Used by ``score="level"`` only (see ``StepwiseFeatureSelection``).
    dispersion : None, "pearson" or float, default=None
        Used by ``score="level"`` only (see ``StepwiseFeatureSelection``).

    Returns
    -------
    EnetGLM
        The best estimator found after grid search cross-validation.

    Raises
    ------
    ValueError
        If the inputs, family or score are invalid, or any candidate criterion
        is nonfinite. The search fails without discarding invalid candidates.
    """
    estimator = EnetGLM(
        family=family, link=link, L1_wt=1.0, fit_intercept=fit_intercept
    )
    if family == "tweedie":
        estimator.set_params(tweedie_power=tweedie_power)
    if groups is not None:
        estimator.set_params(groups=infer_groups(X) if _infers(groups) else groups)

    # Check if X and y are pandas DataFrames/Series and convert them to numpy arrays if necessary
    # X = check_array(X, accept_sparse=True, ensure_all_finite=False)
    y = validate_target(y, len(X)).to_numpy()
    sample_weight = validate_sample_weight(sample_weight, len(X))

    if score not in ["bic", "aic", "deviance", "level"]:
        raise ValueError(
            "Invalid score value. Options are: 'bic', 'aic', 'deviance' or 'level'."
        )
    X = _glm_frame(X)
    X, y, sample_weight = _positive_weight_rows(X, y, sample_weight)
    X = text_as_categories(X)
    check_level_counts(X)
    if groups is None and category_levels(X):
        groups = {}  # A categorical column is one variable.
        estimator.set_params(groups=groups)
    if score == "level":
        if groups is None:
            raise ValueError("score='level' needs groups or categorical columns.")
        check_level(level)

    if groups is None:
        grid = _alpha_grid(
            X, y, sample_weight, family, link, fit_intercept, n_iterations, tweedie_power
        )
    else:
        design = _grouped_design(
            X,
            y,
            sample_weight,
            estimator.groups,
            family,
            link,
            fit_intercept,
            tweedie_power,
        )
        # Without an intercept, the model without variables sets no useful scale.
        largest = design.alpha_max() if design.intercept else np.nan
        grid = _penalty_grid(largest, n_iterations)
    if score == "level":
        scale = design.resolve_dispersion(dispersion)
        prices = dict(zip(design.names, design.prices(level), strict=True))
    common_dispersion = score in ("aic", "bic") and family in ("gamma", "tweedie")
    can_leave = leaves_range(_map_family_link(family, link, tweedie_power))
    param_score = []
    fits = []

    for param in grid:
        estimator = clone(estimator)
        estimator.set_params(
            alpha=param, L1_wt=1.0, fit_intercept=fit_intercept, family=family
        )

        if score == "deviance":
            scores = weighted_cross_val_score(
                estimator, X, y, sample_weight=sample_weight, cv=5, n_jobs=n_jobs
            )
            param_score.append(np.mean(scores))
            if can_leave and np.isneginf(param_score[-1]):
                continue  # Impossible predictions in a fold: this penalty loses.
        else:
            estimator.fit(X=X, y=y, sample_weight=sample_weight)
            if common_dispersion:
                fits.append(
                    (
                        estimator.deviance_,
                        estimator.n_params_,
                        _pearson_dispersion(estimator),
                    )
                )
                continue
            if score == "level":
                cost = sum(prices[name] for name in estimator.selected_groups_)
                param_score.append(estimator.deviance_ / scale + cost)
            else:
                param_score.append(getattr(estimator, f"{score}_"))
        if not np.isfinite(param_score[-1]):
            raise ValueError(
                f"{score} for alpha={param:g} is not finite; cannot compare penalty candidates."
            )
    if common_dispersion:
        price = np.log(len(y)) if score == "bic" else 2.0
        param_score = _common_dispersion_criterion(*zip(*fits, strict=True), price)
        if not np.isfinite(param_score).all():
            raise ValueError(
                f"{score} is not finite; cannot compare penalty candidates without "
                "a finite positive dispersion."
            )
    if score == "deviance":
        if np.isneginf(param_score).all():
            raise ValueError(
                "Every penalty gives held-out predictions outside the range of the "
                "family. Choose another link, such as link='log'."
            )
        best_index = np.argmax(param_score)
    else:
        best_index = np.argmin(param_score)
    best_alpha_value = grid[best_index]
    best_estimator = clone(estimator)
    best_estimator.set_params(
        alpha=best_alpha_value, L1_wt=1.0, fit_intercept=fit_intercept, family=family
    )
    best_estimator.fit(X, y, sample_weight=sample_weight)

    return best_estimator


class LassoFeatureSelection(TransformerMixin, BaseEstimator):
    """
    LassoFeatureSelection selects variables with a penalty and refits surviving
    columns in an unpenalized GLM. Returned coefficients do not retain shrinkage.
    Zero-weight rows are omitted before fitting and tuning. Any nonfinite search
    criterion raises an error rather than returning an arbitrary penalty.

    Parameters
    ----------
    family : str, (default="gaussian")
        The distributional assumption of the model. It can be any of the statsmodels distribution:
        "gaussian", "binomial", "poisson", "gamma", "negativebinomial", "tweedie"
    link : str, optional
        the GLM link function. It can be any of the: "identity", "log", "logit", "probit", "cloglog", "inverse_squared"
    n_iterations : int, default=10
        Number of penalties searched, log-spaced from alpha_max / 1000 to
        alpha_max (see ``grid_search_cv``).
    score : str, default="bic"
        Options: "bic" and "aic" minimize a training criterion; "deviance"
        minimizes the mean total validation deviance across five folds
        (maximizes negative scores). "level" needs ``groups``, and minimizes the
        criterion of ``StepwiseFeatureSelection`` over the lasso path. With
        groups, BIC charges log(n) for every column of a variable, which is a
        high bar for a variable with many levels.
    n_jobs: int, default=-1
        the number of processes. -1 means all the processes
    fit_intercept : bool, default=True
        Add an intercept when no nonzero training constant exists. Supplied
        columns are preserved. A generated intercept is unpenalized and never
        selected: it is absent from ``selected_features_``, ``support_`` and
        transform output.
    tweedie_power : float, default=1.5
        Variance power of the Tweedie family, from 1 to 2. Other families
        ignore it.
    groups : None, "infer" or mapping, default=None
        None selects single columns. If ``X`` has text or categorical columns,
        each of them is one variable, encoded internally and returned as it is,
        and the group lasso is used. A mapping from variable names to column
        labels selects whole variables with the group lasso (see ``EnetGLM``).
        "infer" uses one variable per Patsy term, and needs ``X`` directly from
        ``PatsyTransformer``.
    level : float, default=0.05
        Used by ``score="level"`` only. A smaller value selects fewer variables.
    dispersion : None, "pearson" or float, default=None
        Used by ``score="level"`` only (see ``StepwiseFeatureSelection``).

    Attributes
    ----------
    family : str
        The family of the GLM.
    n_iterations : int
        Number of iterations for the grid search.
    best_estimator_ : EnetGLM
        The best estimator found after grid search cross-validation.
    selected_features_ : ndarray
        The selected input feature names, excluding a generated intercept.
    support_ : ndarray
        Support for original input columns, excluding a generated intercept.
    design_feature_names_ : ndarray
        Names of the fitted design, including a generated intercept if needed.
    design_support_ : ndarray
        Nonzero-coefficient support for the fitted design, including a
        generated intercept. With ``groups``, every column of a selected
        variable.
    groups_ : dict
        Column labels of each variable, without the intercept. Set only with
        ``groups``.
    selected_groups_ : ndarray
        Selected variables, in input order. Set only with ``groups``.
    feature_names_in_ : ndarray
        The input feature names.
    n_features_in_ : int
        Number of original input columns, excluding a generated intercept.
    score : str
        The score used for model selection.
    n_jobs: int
        the number of processes. -1 means all the processes


    """

    def __init__(
        self,
        family: str = "gaussian",
        link: Optional[str] = None,
        n_iterations: int = 10,
        score: str = "bic",
        fit_intercept: bool = True,
        n_jobs: int = -1,
        tweedie_power: float = 1.5,
        *,
        groups=None,
        level: float = 0.05,
        dispersion=None,
    ):
        self.family = family
        self.link = link
        self.n_iterations = n_iterations
        self.score = score
        self.fit_intercept = fit_intercept
        self.n_jobs = n_jobs
        self.tweedie_power = tweedie_power
        self.groups = groups
        self.level = level
        self.dispersion = dispersion

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        sample_weight: Optional[Union[pd.Series, np.ndarray]] = None,
    ):
        """
        Fit the LassoFeatureSelection model and select the best features.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray]
            The input features, can be either a pandas DataFrame or a numpy array.
        y : Optional[Union[pd.Series, np.ndarray]], default=None
            The target values, can be either a pandas Series or a numpy array.
        sample_weight : Optional[Union[pd.Series, np.ndarray]], default=None
            Sample weights to be used during training. Can be either a pandas Series or a numpy array.

        Returns
        -------
        LassoFeatureSelection
            The fitted LassoFeatureSelection model.

        """
        X = _glm_frame(X)
        self.best_estimator_ = grid_search_cv(
            family=self.family,
            link=self.link,
            X=X,
            y=y,
            sample_weight=sample_weight,
            n_iterations=self.n_iterations,
            score=self.score,
            fit_intercept=self.fit_intercept,
            n_jobs=self.n_jobs,
            tweedie_power=self.tweedie_power,
            groups=self.groups,
            level=self.level,
            dispersion=self.dispersion,
        )
        self.feature_names_in_ = self.best_estimator_.feature_names_in_.copy()
        self.n_features_in_ = self.best_estimator_.n_features_in_
        self.design_feature_names_ = self.best_estimator_.design_feature_names_.copy()
        self.design_support_ = np.asarray(self.best_estimator_.coef_) != 0
        if self.best_estimator_.groups is not None:
            self.design_support_ = self.best_estimator_._support.copy()
            self.groups_ = self.best_estimator_.groups_
            self.selected_groups_ = self.best_estimator_.selected_groups_
            self.support_ = self.best_estimator_._input_support.copy()
            self.selected_features_ = self.feature_names_in_[self.support_]
            return self
        self.support_ = self.design_support_[
            pd.Index(self.design_feature_names_).get_indexer(self.feature_names_in_)
        ]
        selected = self.design_support_.copy()
        added_intercept = self.best_estimator_.added_intercept_
        if added_intercept is not None:
            selected[pd.Index(self.design_feature_names_).get_loc(added_intercept)] = False
        self.selected_features_ = self.design_feature_names_[selected]
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """
        Retain the selected input columns, in fitted order.

        Named inputs are aligned to the complete fitted input schema; missing,
        extra or duplicate columns are rejected. Arrays use fitted input order.
        Categorical columns are returned as they are, without encoding.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray]
            The input features, can be either a pandas DataFrame or a numpy array.

        Returns
        -------
        pd.DataFrame
            The transformed data with only the selected features.

        """

        check_is_fitted(self, "selected_features_")
        X = self.best_estimator_._align(X)
        return X.loc[:, self.support_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """
        Get the names of the selected features.

        Parameters
        ----------
        input_features : array-like, optional
            If supplied, must match the original input names and order.

        Returns
        -------
        np.ndarray
            The names of the selected features.

        """
        check_is_fitted(self, "selected_features_")
        if input_features is not None and not same_labels(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_.")
        return self.selected_features_.copy()
