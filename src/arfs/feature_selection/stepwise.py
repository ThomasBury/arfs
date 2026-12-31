"""StepwiseFeatureSelection Submodule

This module selects whole variables for a Generalized Linear Model (GLM) by a
stepwise search. A categorical variable or a spline enters or leaves with all
its encoded columns.

Module Structure:
-----------------
- ``StepwiseFeatureSelection``: the selector

"""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted

from ..utils import validate_sample_weight, validate_target
from ._glm_groups import (
    GroupedDesign,
    check_level,
    check_level_counts,
    encode_training,
    resolve_variables,
    text_as_categories,
)
from ._shadow import select_columns
from .base import _SelectorMixin
from .lasso import (
    _glm_frame,
    _map_family_link,
    _positive_weight_rows,
    _standardize,
    _with_intercept,
)

# Smallest decrease of the criterion that counts as an improvement.
_TOLERANCE = 1e-6


class _Search:
    """Descent on J(S) = deviance(S) / dispersion + sum of prices over S.

    A score or Wald statistic orders the moves, and an exact refit decides.
    """

    def __init__(self, design, prices, dispersion):
        self.design = design
        self.prices = prices
        self.dispersion = dispersion
        self.fits = {}

    def fit(self, chosen):
        if chosen not in self.fits:
            self.fits[chosen] = self.design.refit(chosen)
        return self.fits[chosen]

    def value(self, chosen):
        fit = self.fit(chosen)
        if fit is None:
            return np.inf
        return fit.deviance / self.dispersion + self.prices[list(chosen)].sum()

    def _outside(self, chosen):
        return [i for i in self.design.candidates if i not in chosen]

    def _additions(self, base, additions, limit=np.inf):
        """Estimated criterion of ``base`` plus each set of variables.

        A set is left out when even twice its score statistic could not bring the
        criterion below ``limit``. This saves most refits of swaps and pairs. It is
        a shortcut, not a bound: rows with extreme values can break it.
        """
        fit = self.fit(base)
        if fit is None or not additions:
            return []
        statistics = self.design.entry_statistics(fit, base, additions)
        gains = statistics / self.dispersion
        start = self.value(base)
        moves = []
        for added, gain in zip(additions, gains, strict=True):
            cost = start + self.prices[list(added)].sum()
            if cost - 2 * gain < limit:
                moves.append((cost - gain, tuple(sorted(base + added))))
        return moves

    def _single_moves(self, chosen):
        """Add or remove one variable. No move is left out."""
        moves = self._additions(chosen, [(i,) for i in self._outside(chosen)])
        if chosen:
            fit = self.fit(chosen)
            losses = self.design.exit_statistics(fit, chosen) / self.dispersion
            for index, loss in zip(chosen, losses, strict=True):
                left = tuple(i for i in chosen if i != index)
                moves.append((self.value(chosen) + loss - self.prices[index], left))
        return moves

    def _swaps(self, chosen):
        """Replace one variable by another."""
        additions = [(i,) for i in self._outside(chosen)]
        moves = []
        for index in chosen:
            left = tuple(i for i in chosen if i != index)
            moves += self._additions(left, additions, self.value(chosen))
        return moves

    def _pairs(self, chosen):
        """Add two variables that may only help together."""
        additions = list(combinations(self._outside(chosen), 2))
        return self._additions(chosen, additions, self.value(chosen))

    def descend(self, chosen):
        """Follow improving moves until none of those tried is left."""
        while True:
            limit = self.value(chosen) - _TOLERANCE
            better = None
            for moves in (self._single_moves, self._swaps, self._pairs):
                ordered = (candidate for _, candidate in sorted(moves(chosen)))
                better = next((c for c in ordered if self.value(c) < limit), None)
                if better is not None:
                    break
            if better is None:
                return chosen
            chosen = better


class StepwiseFeatureSelection(_SelectorMixin, BaseEstimator):
    """Select whole variables for a GLM by a stepwise search.

    The search minimizes, over sets S of variables,

        deviance(S) / dispersion + sum of cutoff(v) for v in S,

    where cutoff(v) is the chi-square quantile with upper-tail probability
    ``level / m`` and as many degrees of freedom as v has independent columns; m
    is the number of candidate variables. A variable stays only if removing it
    raises the scaled deviance by more than its cutoff, so a variable with many
    levels and a numeric one face the same bar.

    ``X`` can be the original table. Text and categorical columns are then encoded
    internally, each is one variable, and the original columns are returned. A
    table that is already encoded needs ``groups``.

    The result does not depend on the order of the columns. Variables are
    processed in the order of their labels. The search runs from the empty model
    and from the full model, and keeps the better end point. Each run adds,
    removes or swaps one variable, or adds two together, until no move that it
    tries improves the criterion. Score and Wald statistics order the moves, and
    an exact refit decides. Every single addition and removal is refitted. To save
    time, swaps and pairs with a far too small score statistic are not, which can
    miss an improvement if some rows have extreme values. A better model can
    exist: look at ``models_`` for close alternatives.

    ``level`` tunes the search. It is not an error rate, because the same data
    choose and assess the variables. For the same reason, p-values of a GLM
    refitted on these data are too small.

    Parameters
    ----------
    family : str, default="gaussian"
        "gaussian", "binomial", "poisson", "gamma", "negativebinomial" or
        "tweedie".
    link : str, optional
        "identity", "log", "logit", "probit", "cloglog" or "inverse_squared".
        None uses the default link of the family.
    groups : None, "infer" or mapping, default=None
        The columns of each variable. None makes every column a variable, which
        suits a table with text or categorical columns. Numeric codes, such as a
        region number, need the pandas ``category`` type to count as levels.
        "infer" uses one variable per Patsy term, and needs ``X`` directly from
        ``PatsyTransformer``. A mapping gives the column labels of each variable;
        columns it does not list are variables of their own.
    level : float, default=0.05
        Between 0 and 1. A smaller value selects fewer variables.
    dispersion : None, "pearson" or float, default=None
        Dispersion shared by all models. None uses 1 for the binomial, Poisson and
        negative binomial families, and the Pearson estimate for the others. Use
        "pearson" for overdispersed counts: with 1, noise can look like signal.
        The estimate comes from the model with every variable, and needs at least
        two rows per parameter. With few expected events per level it is
        unreliable.
    fit_intercept : bool, default=True
        Add an intercept if no column is a nonzero constant. The first such
        column serves as the intercept, and is always kept.
    tweedie_power : float, default=1.5
        Variance power of the Tweedie family, from 1 to 2.

    Attributes
    ----------
    evidence_ : pandas.DataFrame
        One row per variable, in input order: ``variable``, ``n_columns``,
        ``rank`` (independent columns), ``selected``, ``deviance_drop`` and
        ``cutoff``. The drop is the scaled fall in deviance due to the variable,
        given the other selected ones. It is missing if a model did not converge.
    models_ : pandas.DataFrame
        The ten best models among those fitted, best first: ``variables``,
        ``criterion`` and ``difference`` from the best one.
    starts_ : pandas.DataFrame
        End point of each run: ``variables`` and ``criterion``, indexed by
        "empty" and "full". A run is missing if its first model cannot be fitted.
    criterion_ : float
        Criterion of the selected model.
    dispersion_ : float
        Dispersion used.
    groups_ : dict
        Column labels of each variable, without the intercept.
    selected_groups_ : numpy.ndarray
        Selected variables, in input order.
    selected_features_ : numpy.ndarray
        Selected columns, in input order.
    support_ : numpy.ndarray
        Mask of the selected columns.
    feature_names_in_ : numpy.ndarray
        Input column labels. Arrays receive pred_0, pred_1, and so on.
    n_features_in_ : int
        Number of input columns.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from arfs.feature_selection import StepwiseFeatureSelection
    >>> rng = np.random.default_rng(0)
    >>> region = pd.Series(rng.choice(list("abcd"), 500), name="region")
    >>> X = pd.DataFrame({"region": region, "noise": rng.normal(size=500)})
    >>> y = 1.0 * (region == "c") + rng.normal(size=500)
    >>> selector = StepwiseFeatureSelection().fit(X, y)
    >>> [str(name) for name in selector.get_feature_names_out()]
    ['region']

    If the table is already encoded, name the columns of each variable.

    >>> X = pd.get_dummies(X, drop_first=True, dtype=float)
    >>> groups = {"region": ["region_b", "region_c", "region_d"]}
    >>> selector = StepwiseFeatureSelection(groups=groups).fit(X, y)
    >>> [str(name) for name in selector.selected_groups_]
    ['region']
    >>> [str(name) for name in selector.get_feature_names_out()]
    ['region_b', 'region_c', 'region_d']
    """

    def __init__(
        self,
        family="gaussian",
        link=None,
        groups=None,
        level=0.05,
        dispersion=None,
        fit_intercept=True,
        tweedie_power=1.5,
    ):
        self.family = family
        self.link = link
        self.groups = groups
        self.level = level
        self.dispersion = dispersion
        self.fit_intercept = fit_intercept
        self.tweedie_power = tweedie_power

    def fit(self, X, y, sample_weight=None):
        """Select the variables.

        Parameters
        ----------
        X : pandas.DataFrame or array-like of shape (n_samples, n_features)
            Numeric, boolean, text or categorical columns, without missing
            values.
        y : array-like of shape (n_samples,)
            Response.
        sample_weight : array-like of shape (n_samples,), optional
            Variance weights, such as the exposure of a claim frequency. Rows of
            weight zero are left out.

        Returns
        -------
        self : object
            The fitted selector.
        """
        check_level(self.level)
        family = _map_family_link(self.family, self.link, self.tweedie_power)
        y = validate_target(y, len(X)).to_numpy()
        sample_weight = validate_sample_weight(sample_weight, len(X))
        X = _glm_frame(X)
        labels = X.columns
        # Before any copy of X, which would lose the metadata of Patsy.
        variables = resolve_variables(X, labels, self.groups)
        X, y, sample_weight = _positive_weight_rows(X, y, sample_weight)
        X = text_as_categories(X)
        check_level_counts(X)
        encoded, origin, _ = encode_training(X)
        exog, added = _with_intercept(encoded, self.fit_intercept)
        _, intercept = _standardize(exog, sample_weight)
        offset = int(added is not None)
        design = GroupedDesign.build(
            exog, offset, labels, origin, variables, y, sample_weight, family, intercept
        )
        dispersion = design.resolve_dispersion(self.dispersion)
        search = _Search(design, design.prices(self.level), dispersion)

        ends = {}
        for name, start in (("empty", ()), ("full", tuple(design.candidates))):
            if design.rank(start) < len(y) and search.fit(start) is not None:
                ends[name] = search.descend(start)
        if not ends:
            raise ValueError(
                "Neither the empty nor the full model can be fitted. Fit an "
                "intercept or choose another link."
            )
        best = min(ends.values(), key=search.value)

        def names(chosen):
            return tuple(design.names[i] for i in design.input_order(chosen))

        failed = sum(fit is None for fit in search.fits.values())
        if failed:
            warnings.warn(
                f"{failed} of {len(search.fits)} models did not converge and were "
                "left out of the comparison.",
                ConvergenceWarning,
                stacklevel=2,
            )
        self.criterion_ = search.value(best)
        self.dispersion_ = dispersion
        self.starts_ = pd.DataFrame(
            {
                "variables": [names(end) for end in ends.values()],
                "criterion": [search.value(end) for end in ends.values()],
            },
            index=list(ends),
        )
        ranked = sorted(
            (search.value(chosen), len(chosen), chosen)
            for chosen, fit in search.fits.items()
            if fit is not None
        )[:10]
        self.models_ = pd.DataFrame(
            {
                "variables": [names(chosen) for _, _, chosen in ranked],
                "criterion": [value for value, _, _ in ranked],
                "difference": [value - self.criterion_ for value, _, _ in ranked],
            }
        )
        self.evidence_ = self._evidence(search, best)
        self.groups_ = design.group_columns(labels)
        self.selected_groups_ = pd.Series(names(best), dtype=object).to_numpy()
        self.support_ = np.zeros(len(labels), dtype=bool)
        self.support_[design.input_columns(best)] = True
        if intercept is not None and added is None:
            self.support_[origin[intercept]] = True
        self.feature_names_in_ = labels.to_numpy(copy=True)
        self.n_features_in_ = len(labels)
        self.selected_features_ = self.feature_names_in_[self.support_]
        return self

    @staticmethod
    def _evidence(search, best):
        design = search.design
        rows = []
        for index in design.input_order(range(len(design.names))):
            rank = int(design.ranks[index])
            drop = np.nan
            if rank:
                without = search.fit(tuple(i for i in best if i != index))
                present = search.fit(tuple(sorted({*best, index})))
                if without is not None and present is not None:
                    drop = (without.deviance - present.deviance) / search.dispersion
            rows.append(
                {
                    "variable": design.names[index],
                    "n_columns": len(design.members[index]),
                    "rank": rank,
                    "selected": index in best,
                    "deviance_drop": drop,
                    "cutoff": search.prices[index],
                }
            )
        columns = [
            "variable",
            "n_columns",
            "rank",
            "selected",
            "deviance_drop",
            "cutoff",
        ]
        return pd.DataFrame(rows, columns=columns)

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_

    def transform(self, X):
        """Keep the selected columns.

        Parameters
        ----------
        X : pandas.DataFrame or array-like
            Data with the selected columns. An array needs every fitted column, in
            fitted order.

        Returns
        -------
        pandas.DataFrame
            The selected columns, in fitted order.
        """
        check_is_fitted(self, "support_")
        named = isinstance(X, pd.DataFrame)
        X = _glm_frame(X)
        if not named:
            if X.shape[1] != self.n_features_in_:
                raise ValueError("X must have the fitted number of input features.")
            X.columns = self.feature_names_in_
        return select_columns(X, self.selected_features_)
