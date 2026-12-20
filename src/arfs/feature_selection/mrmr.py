"""MRMR Feature Selection Module

This module provides MinRedundancyMaxRelevance (MRMR) feature selection for
classification or regression tasks. The default scores follow the fast FCQ
variant of Zhao, Anand and Wang (2019): the F statistic of each candidate
divided by its mean absolute correlation with the features already selected.
Predictors can be numeric or nominal without encoding: nominal predictors use
the matching ANOVA or contingency-table F, and the correlation ratio or
Cramer's V in place of the correlation.

Module Structure:
-----------------
- ``MinRedundancyMaxRelevance``: MRMR feature selection class for classification or regression tasks.
"""

import functools
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import BaseEstimator
from sklearn.feature_selection._base import SelectorMixin
from sklearn.utils import resample
from sklearn.utils.validation import check_is_fitted
from tqdm.auto import tqdm

from ..association import _PERFECT, _mrmr_redundancy, _mrmr_relevance
from ..utils import exact_column_labels, validate_sample_weight, validate_target
from ._shadow import _label_index, select_columns

FLOOR = 0.001


def _domain(label):
    return str(label).split("_")[0]


def _reduce_defined(row, reducer):
    """Apply a custom reducer to the defined pair scores of one candidate."""
    defined = row.dropna()
    if defined.empty:
        return np.nan
    return getattr(defined, reducer)() if isinstance(reducer, str) else reducer(defined)


class MinRedundancyMaxRelevance(SelectorMixin, BaseEstimator):
    """MRMR feature selection for a classification or a regression task.

    Greedy forward selection: each step picks the candidate with the largest
    relevance divided by its redundancy with the features already selected.
    The defaults implement the FCQ criterion of Zhao, Anand and Wang (2019),
    ``F(Y, X_i) / mean_{s in S} |rho(X_s, X_i)|``. For a classification task the
    target should be of object or pandas category dtype; for a regression
    task it should be numeric. Predictors can be numeric or nominal, without
    encoding.

    Parameters
    ----------
    n_features_to_select: int
        Number of features to select.
    relevance_func: callable, optional
        Relevance function taking "X", "y" and "sample_weight" and returning a
        pd.Series of finite nonnegative scores indexed by predictor names.
        Missing/NaN scores make a predictor unavailable. The default is the raw
        F statistic of each predictor (see Notes).
    redundancy_func: callable, optional
        Redundancy function taking "X", "sample_weight", "target" (the last
        selected feature) and "features" (the candidates) and returning a
        pd.Series of scores indexed by candidate. Absolute values are used,
        floored at 0.001; NaN marks an undefined pair. An aggregate within
        1e-12 of 1 marks perfect redundancy and scores the candidate zero, and
        a candidate without a defined pair takes the median aggregate of the
        other candidates at its step (see Notes). The default is the absolute
        correlation-type association described in the Notes.
    denominator_func: str or callable (optional, default=np.mean)
        Synthesis function to apply to the denominator of MRMR score.
        If string, name of method. Supported: 'max', 'mean'.
        If callable, it should take an iterable as input and return a scalar.
        The perfect-redundancy mask assumes aggregates in [0, 1].
    task: str
        either "regression" or "classification"
    only_same_domain: bool (optional, default=False)
        If False, all the necessary correlation coefficients are computed.
        If True, only features belonging to the same domain are compared, and
        pairs from different domains keep the 0.001 floor.
        Domain is defined by the string preceding the first underscore:
        for instance "cusinfo_age" and "cusinfo_income" belong to the same domain, whereas "age" and "income" don't.
    n_jobs: int (optional, default=1)
        Passed to the relevance and redundancy functions. The default
        statistics validate it and run in-process: numeric pairs are
        vectorized and nominal ones need one pass over the rows.
    show_progress: bool (optional, default=True)
        If False, no progress bar is displayed.
        If True, a TQDM progress bar shows the number of features processed.
    sample_size : int or None, default=None
        Optional maximum number of rows used to estimate both relevance and
        redundancy. Draw without replacement only when the input exceeds this
        positive integer. Classification draws are stratified by target;
        regression draws are uniform. None uses all rows. Weights are subset
        positionally, not used as sampling probabilities or rescaled.
    random_state : int, RandomState instance or None, default=None
        Controls row sampling. An integer replays each fit; a RandomState
        instance advances; None uses NumPy's global RNG when sampling is needed.

    Attributes
    ----------
    selected_features_ : list
        Selected feature names, in selection order. ``fit`` always returns self.
    relevance_ : pd.Series
        Relevance scores of available predictors.
    redundancy_ : pd.Series
        Aggregate redundancy at each feature's selection step; NaN when it was
        undefined, as when no pair with earlier picks was defined.
    redundancy : pd.DataFrame
        Pair scores for available predictors against selected features used in
        later selection steps. Columns follow selection order and omit the last
        selected feature, which needs no further comparisons. NaN marks a pair
        that is undefined on its rows.
    relevance_func_, redundancy_func_ : callable
        Callbacks resolved from the current parameters during fit.
    n_features_in_ : int
        number of input predictors
    ranking_ : pd.DataFrame
        name and scores for the selected features
    support_ : list of bool
        the list of the selected X-columns
    sample_indices_ : ndarray or None
        Original row positions used for estimation, in input order. None means
        all rows; empty selections do not draw a sample.
    n_samples_fit_ : int
        Number of rows supplied to the relevance and redundancy callbacks,
        before their missing-value handling.

    Notes
    -----
    **Default statistics.** Relevance is the F statistic of each predictor
    against the target, unbounded as in FCQ: ``f_regression`` for numeric
    predictors in regression, the one-way ANOVA F (``f_classif``) across
    classes for numeric predictors in classification, the one-way ANOVA F of the
    response across levels for nominal predictors in regression, and the
    Pillai-trace F of the contingency table for nominal predictors in
    classification. Redundancy is ``|Pearson r|`` between numeric features (as in
    the paper), the correlation ratio between a nominal and a numeric feature,
    and uncorrected Cramer's V between nominal features. Each pair is computed
    on the positive-weight rows where both values are observed. Weights are
    frequency counts: their total sets the degrees of freedom, so do not
    normalize them, and integer weights reproduce row replication except at
    the availability boundary below.

    **Departures from Zhao et al. (2019).**

    - Nominal predictors are scored as one column rather than dummy-encoded.
      For a two-level predictor every default statistic equals the paper's
      statistic for its dummy. With L levels the F is per degree of freedom,
      so it is near 1 for noise of any type. The correlation ratio and V
      have chance level about sqrt((L - 1) / N), against about 1 / sqrt(N)
      for Pearson, so multi-level nominal features count as more redundant.
    - Classification with more than two classes uses the ANOVA and Pillai F
      above; the paper covers binary targets.
    - Each pair score is floored at 0.001, and a candidate whose aggregate
      redundancy is 1 within 1e-12 (perfect association with every selected
      feature) scores zero. Both follow the ``mrmr`` package of Mazzanti; the paper has
      neither. An exact copy of one of several selected features is penalized
      only through the mean and can still be selected.
    - Each statistic needs at least 10 residual degrees of freedom on its
      rows, in weight mass and in positive-weight rows: 2 is subtracted for a
      correlation, the number of levels for a nominal, or the larger level
      count of a table. With fewer, chance F values are so heavy-tailed that a
      nearly unique nominal or a column observed on a few rows would outrank
      real signal, and a pair on a few shared rows can be perfectly associated
      by chance. Such predictors are unavailable, and the fit warns naming
      them. Just above the minimum the tail is still heavier than on many rows:
      noise observed on 12 rows exceeds F = 22 with probability about 1e-3,
      against 3e-6. The paper assumes complete data and many rows.
    - Missing values are handled by pairwise deletion. A pair is undefined
      when its shared rows fall below that minimum or a variable is constant
      on them, and undefined pairs are left out of the aggregate. A candidate
      with no defined pair has unknown redundancy: rather than the floor, which
      would credit it 1,000 times its F, or 1, which would treat it as fully
      redundant, it takes the median finite aggregate, after the perfect mask,
      of the candidates at its step with a defined pair (1 if there are none).
      The fit warns when such a candidate is selected. With
      ``only_same_domain``, a candidate whose same-domain pairs are all
      undefined is unknown whatever its floors across domains, and candidates
      with no same-domain pick are left out of the median.
    - Pearson correlation is sensitive to outliers and heavy tails, as in the
      paper; transform such features first if this matters.

    Ties follow the input column order. Zero-relevance predictors remain eligible:
    MRMR fills the requested count rather than testing significance. As in FCQ,
    the quotient favors near-zero redundancy: a noise feature whose chance
    correlation with the selected set reaches the floor scores 1,000 times its F,
    so it can outrank an informative feature correlated with those already
    selected. Missing
    custom scores or zero input columns yield an empty fitted selection; a zero
    requested count does too. Perfect separation gives the largest float as
    relevance; such candidates are ordered by redundancy, and their recorded
    score can overflow to infinity. The first selected feature keeps the
    historical ranking convention of an infinite MRMR score and zero recorded
    redundancy.

    For p available predictors and k > 0 selected features, the redundancy table
    stores at most k - 1 columns: O(p k) float64 values, rather than a full square.
    Empty selections store no columns.
    Recognized mean/max reducers operate across rows together and skip
    undefined pairs; arbitrary callable reducers receive each candidate's defined
    pair scores as a labeled Series in selection order.

    Sampling changes scores and can change selected features. It does not reduce
    the redundancy table's feature-count cost. Rare predictor levels can disappear;
    a draw losing any positive-weight target class is rejected. Default row
    handling and weight-mass requirements still apply after sampling. In
    particular, frequency-weight relevance uses the smaller retained mass.
    Check selection stability and held-out utility before choosing a row cap.

    References
    ----------
    Zhao, Z., Anand, R. and Wang, M. (2019). Maximum Relevance and Minimum
    Redundancy Feature Selection Methods for a Marketing Machine Learning
    Platform. IEEE DSAA 2019. arXiv:1908.05376.

    Example
    -------
    >>> from sklearn.datasets import make_classification, make_regression
    >>> X, y = make_regression(n_samples = 1000, n_features = 50, n_informative = 5, shuffle=False) # , n_redundant = 5
    >>> X = pd.DataFrame(X)
    >>> y = pd.Series(y)
    >>> pred_name = [f"pred_{i}" for i in range(X.shape[1])]
    >>> X.columns = pred_name
    >>> y.name = "target"
    >>> fs_mrmr = MinRedundancyMaxRelevance(
    >>>                  n_features_to_select=5,
    >>>                  relevance_func=None,
    >>>                  redundancy_func=None,
    >>>                  task="regression", #"classification",
    >>>                  denominator_func=np.mean,
    >>>                  only_same_domain=False,
    >>>                  show_progress=True)
    >>> #fs_mrmr.fit(X=X, y=y.astype(str), sample_weight=None)
    >>> fs_mrmr.fit(X=X, y=y, sample_weight=None)
    """

    def __init__(
        self,
        n_features_to_select,
        relevance_func=None,
        redundancy_func=None,
        task="regression",
        denominator_func=np.mean,
        only_same_domain=False,
        n_jobs=1,
        show_progress=True,
        sample_size=None,
        random_state=None,
    ):
        self.n_features_to_select = n_features_to_select
        self.relevance_func = relevance_func
        self.redundancy_func = redundancy_func
        self.denominator_func = denominator_func
        self.only_same_domain = only_same_domain
        self.show_progress = show_progress
        self.n_jobs = n_jobs
        self.task = task
        self.sample_size = sample_size
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        """Fit the selector and return self; scores are stored in fitted attributes.

        Parameters
        ----------
        X : pd.DataFrame, shape (n_samples, n_features)
            Predictor data.
        y : array-like or pd.Series of shape (n_samples,)
            Target vector. Must be numeric for regression or categorical for classification.
        sample_weight : pd.Series, optional, shape (n_samples,)
            The default statistics treat weights as frequency counts: their
            total sets each F's degrees of freedom, so integer weights
            reproduce row replication, except that each statistic also needs
            10 residual degrees of freedom in positive-weight rows. Rescaling
            weights changes the scores and which predictors are available,
            so do not normalize them. Custom callbacks define their own
            weight meaning.

        Returns
        -------
        self : object
            Fitted selector.
        """
        if self.task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'.")
        self.relevance_func_ = self.relevance_func
        self.redundancy_func_ = self.redundancy_func
        if self.relevance_func_ is None:
            self.relevance_func_ = functools.partial(
                _mrmr_relevance, task=self.task, n_jobs=self.n_jobs
            )
        if self.redundancy_func_ is None:
            self.redundancy_func_ = functools.partial(
                _mrmr_redundancy, n_jobs=self.n_jobs
            )

        if (
            isinstance(self.n_features_to_select, (bool, np.bool_))
            or not isinstance(self.n_features_to_select, (int, np.integer))
            or self.n_features_to_select < 0
        ):
            raise ValueError("n_features_to_select must be a nonnegative integer.")

        if self.sample_size is not None and (
            isinstance(self.sample_size, (bool, np.bool_))
            or not isinstance(self.sample_size, (int, np.integer))
            or self.sample_size <= 0
        ):
            raise ValueError("sample_size must be a positive integer or None.")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X is not a pd.DataFrame")
        X = exact_column_labels(X)
        self.feature_names_in_ = X.columns.to_numpy()
        if not X.columns.is_unique:
            raise ValueError("X must have unique column labels.")

        target = validate_target(y, len(X)).rename("target")
        sample_weight = validate_sample_weight(sample_weight, len(X))
        if self.task == "classification":
            target = target.astype("category")

        self.sample_indices_ = None
        if (
            self.sample_size is not None
            and len(X) > self.sample_size
            and self.n_features_to_select > 0
            and X.shape[1] > 0
        ):
            self.sample_indices_ = np.sort(
                resample(
                    np.arange(len(X)),
                    replace=False,
                    n_samples=self.sample_size,
                    random_state=self.random_state,
                    stratify=target.cat.codes
                    if self.task == "classification"
                    else None,
                )
            )
            sampled_target = target.iloc[self.sample_indices_]
            sampled_weight = (
                None if sample_weight is None else sample_weight[self.sample_indices_]
            )
            sampled_weight = validate_sample_weight(sampled_weight, self.sample_size)
            if self.task == "classification":
                full_classes = (
                    target[sample_weight > 0] if sample_weight is not None else target
                )
                sampled_classes = (
                    sampled_target[sampled_weight > 0]
                    if sampled_weight is not None
                    else sampled_target
                )
                if sampled_classes.nunique() != full_classes.nunique():
                    raise ValueError(
                        "Sampling lost a positive-weight target class; increase "
                        "sample_size or use sample_size=None."
                    )
            X = X.iloc[self.sample_indices_]
            target, sample_weight = sampled_target, sampled_weight
        self.n_samples_fit_ = len(X)

        if self.n_features_to_select == 0 or X.shape[1] == 0:
            self.relevance = pd.Series(dtype=float)
        else:
            self.relevance = self.relevance_func_(
                X=X, y=target, sample_weight=sample_weight
            )
        if (
            not isinstance(self.relevance, pd.Series)
            or not self.relevance.index.is_unique
        ):
            raise ValueError("Relevance must be a Series with unique predictor labels.")
        if not self.relevance.index.isin(X.columns).all():
            raise ValueError("Relevance contains unknown predictor labels.")
        available = self.relevance.dropna()
        if not np.isfinite(available).all() or (available < 0).any():
            raise ValueError(
                "Available relevance scores must be finite and nonnegative."
            )
        self.relevance = self.relevance.reindex(X.columns)
        self.features = self.relevance[~self.relevance.isna()].index.to_list()
        self.relevance = self.relevance.loc[self.features]
        self.redundancy = pd.DataFrame(index=self.features, dtype=float)
        self.n_features_to_select_ = min(self.n_features_to_select, len(self.features))
        self.n_features_in_ = X.shape[1]
        available = set(self.features)
        unavailable = [label for label in X.columns if label not in available]
        if self.n_features_to_select > 0 and unavailable:
            shown = ", ".join(map(repr, unavailable[:10]))
            requested = min(self.n_features_to_select, X.shape[1])
            message = (
                f"{len(unavailable)} of {X.shape[1]} predictors have no relevance "
                f"score and cannot be selected: {shown}"
                + (", ..." if len(unavailable) > 10 else "")
                + "."
            )
            if self.n_features_to_select_ < requested:
                message += (
                    f" Selecting {self.n_features_to_select_} instead of {requested}."
                )
            warnings.warn(message, UserWarning)

        self.selected_features = []
        self.not_selected_features = self.features.copy()
        self.ranking_ = pd.Series(
            dtype="float64"
        )  # pd.DataFrame(columns=['var_name', 'mrmr', 'relevancy', 'redundancy'])
        self.redundancy_ = pd.Series(dtype="float64")
        self.run_feature_selection(X, sample_weight)
        unscored = [
            feature
            for feature in self.selected_features[1:]
            if np.isnan(self.redundancy_.loc[feature])
        ]
        if unscored:
            warnings.warn(
                f"Aggregate redundancy with earlier picks is undefined for "
                f"{unscored}; each was scored with the median aggregate of the "
                "candidates with a defined pair at its step, or 1 when there "
                "were none.",
                UserWarning,
            )

        # store the output in the sklearn flavour
        self.relevance_ = self.relevance
        self.ranking_ = pd.concat(
            [self.ranking_, self.relevance_, self.redundancy_], axis=1
        )
        self.ranking_.columns = ["mrmr", "relevance", "redundancy"]
        self.ranking_ = self.ranking_.loc[self.selected_features]

        # Set back the mrmr score to Inf for the first selected feature to avoid dividing by zero
        if self.selected_features:
            self.ranking_.iloc[0, 0] = float("Inf")

        self.selected_features_ = self.selected_features
        # Index lookups match missing labels, which equality cannot compare.
        self.support_ = _label_index(self.feature_names_in_).isin(
            _label_index(self.selected_features)
        )
        self.not_selected_features_ = self.not_selected_features

        return self

    def transform(self, X):
        """
        Transform the data, returns a transformed version of `X`.

        Parameters
        ----------
        X : pandas.DataFrame of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        X_new : pandas.DataFrame or polars.DataFrame
            Selected columns in rank order, the order of
            ``get_feature_names_out()``.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X is not a dataframe")
        return select_columns(X, self.selected_features_)

    def fit_transform(self, X, y, sample_weight=None, **fit_params):
        """
        Fit to data, then transform it.
        Fits transformer to `X` and `y` and optionally sample_weight
        with optional parameters `fit_params`
        and returns a transformed version of `X`.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.
        y :  array-like of shape (n_samples,) or (n_samples, n_outputs), \
                default=None
            Target values (None for unsupervised transformations).
        sample_weight :  array-like of shape (n_samples,) or (n_samples, n_outputs), \
                default=None
            sample weight values.
        **fit_params : dict
            Additional fit parameters.
            
        Returns
        -------
        X_new : pandas.DataFrame or polars.DataFrame
            Selected columns in the order described by ``transform``.
        """
        return self.fit(X=X, y=y, sample_weight=sample_weight).transform(X)

    def _get_support_mask(self):
        check_is_fitted(self, "support_")

        return self.support_

    def _rank_order(self):
        # Position of each ranked feature among the selected features in input order.
        selected = list(self.feature_names_in_[self.get_support()])
        return np.array(
            [selected.index(name) for name in self.selected_features_], dtype=int
        )

    def get_feature_names_out(self, input_features=None):
        """Return the selected feature names in rank order, as ``transform`` does.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Input feature names. If given, they must match ``feature_names_in_``.

        Returns
        -------
        feature_names_out : numpy.ndarray of object
            Selected feature names in rank order.
        """
        return super().get_feature_names_out(input_features)[self._rank_order()]

    def inverse_transform(self, X):
        """Place the rank-ordered selected columns at their fitted positions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_selected_features)
            Selected columns in rank order, as returned by ``transform``.

        Returns
        -------
        X_original : numpy.ndarray or sparse matrix of shape (n_samples, n_features_in_)
            ``X`` with zero columns inserted for the features not selected.
        """
        support = self.get_support()
        selected = np.flatnonzero(support)
        if issparse(X):
            # The parent's sparse path calls this method on column counts, so
            # reorder the columns here and build the CSC layout directly.
            if X.shape[1] != len(selected):
                raise ValueError("X has a different shape than during fitting.")
            X = X.tocsc()[:, np.argsort(self._rank_order())].tocsc()
            counts = np.zeros(support.size, dtype=X.indptr.dtype)
            counts[selected] = np.diff(X.indptr)
            indptr = np.concatenate([[0], np.cumsum(counts)])
            return type(X)(
                (X.data, X.indices, indptr), shape=(X.shape[0], support.size)
            )
        Xt = super().inverse_transform(X)
        Xt[:, selected[self._rank_order()]] = Xt[:, selected]
        return Xt

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.target_tags.required = True
        return tags

    def select_next_feature(
        self,
        not_selected_features,
        selected_features,
        relevance,
        redundancy,
        X,
        sample_weight=None,
    ):
        score_numerator = relevance.loc[not_selected_features]

        if selected_features:
            last_selected_feature = selected_features[-1]
            # Pairs left uncompared, across domains, keep the floor.
            redundancy[last_selected_feature] = FLOOR
            compared = not_selected_features
            if self.only_same_domain:
                domain = _domain(last_selected_feature)
                compared = [c for c in not_selected_features if _domain(c) == domain]
            if compared:
                redundancy.loc[compared, last_selected_feature] = (
                    self.redundancy_func_(
                        X=X,
                        sample_weight=sample_weight,
                        target=last_selected_feature,
                        features=compared,
                    )
                    .abs()
                    .clip(lower=FLOOR)
                )
            candidates = redundancy.loc[not_selected_features, selected_features]
            reducer = self.denominator_func
            if reducer is np.mean or (isinstance(reducer, str) and reducer == "mean"):
                score_denominator = candidates.mean(axis=1)
            elif reducer is np.max or (isinstance(reducer, str) and reducer == "max"):
                score_denominator = candidates.max(axis=1)
            else:
                score_denominator = candidates.apply(
                    _reduce_defined, axis=1, reducer=reducer
                )
            score_denominator = score_denominator.astype(float)
            compared = candidates.notna().to_numpy()
            if self.only_same_domain:
                # Pairs across domains hold the floor without being compared, so
                # a candidate whose compared pairs are all undefined is unknown.
                peers = (
                    np.array([_domain(c) for c in not_selected_features])[:, None]
                    == np.array([_domain(s) for s in selected_features])[None, :]
                )
                compared = compared & peers
                score_denominator = score_denominator.mask(
                    peers.any(axis=1) & ~compared.any(axis=1), np.nan
                )
            measured = compared.any(axis=1)
            # Perfect association with every selected feature scores zero.
            score_denominator = score_denominator.mask(
                (score_denominator - 1).abs() <= _PERFECT, np.inf
            )
        else:
            score_denominator = pd.Series(1.0, index=not_selected_features)
            measured = np.zeros(len(not_selected_features), dtype=bool)
        # Unknown redundancy is neither credited as low nor treated as full: it
        # takes the median finite aggregate of the candidates with a defined
        # compared pair, so floors across domains do not count (1 if none).
        values = score_denominator.to_numpy()
        pool = values[measured & np.isfinite(values)]
        denominator = score_denominator.fillna(np.median(pool) if pool.size else 1.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            score = score_numerator / denominator
            key = score.to_numpy(dtype=float)
            overflow = np.isposinf(key)
            if overflow.any():
                # A maximal relevance over a small denominator overflows to
                # infinity, which would hide the redundancy: compare quotients
                # of the relevance scaled by an exact power of two.
                key = np.where(
                    overflow,
                    np.ldexp(score_numerator.to_numpy(dtype=float), -64)
                    / denominator.to_numpy(dtype=float),
                    -np.inf,
                )
        # Undefined scores rank last, as pandas' argmax skips them.
        key = np.where(np.isnan(key), -np.inf, key)
        best_feature = not_selected_features[int(np.argmax(key))]

        return best_feature, score, score_denominator

    def update_ranks(self, best_feature, score, score_denominator):
        # The first feature has no selected peers; record zero redundancy.
        redundancy = (
            score_denominator.loc[best_feature] if self.selected_features else 0.0
        )
        self.ranking_ = pd.concat(
            [
                self.ranking_,
                pd.Series({best_feature: score.loc[best_feature]}, dtype="float64"),
            ]
        )
        self.redundancy_ = pd.concat(
            [self.redundancy_, pd.Series({best_feature: redundancy}, dtype="float64")]
        )
        self.selected_features.append(best_feature)
        self.not_selected_features.remove(best_feature)

    def run_feature_selection(self, X, sample_weight=None):
        for i in tqdm(
            range(self.n_features_to_select_), disable=not self.show_progress
        ):
            # Consolidate in batches to avoid fragmentation on large selections.
            if i and i % 64 == 0:
                self.redundancy = self.redundancy.copy()
            best_feature, score, score_denominator = self.select_next_feature(
                self.not_selected_features,
                self.selected_features,
                self.relevance,
                self.redundancy,
                X,
                sample_weight,
            )
            self.update_ranks(best_feature, score, score_denominator)
