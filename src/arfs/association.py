"""Parallelized Association and Correlation matrix

This module provides parallelized methods for computing associations.
Namely, correlation, correlation ratio, Theil's U, Cramer's V

They are the basis of the MRmr feature selection.

Observation weights are positional, finite and nonnegative, with positive
mass after the frame's missing-value policy. Weights are not normalized.
Direct pairwise statistics require complete one-dimensional observations.
Grouped statistics omit zero-mass groups and contingency margins; ANOVA and
Cramer's V reject inputs with fewer than two usable groups/categories.
Relevance functions reject missing/nonfinite responses before applying any
predictor missing-value policy. handle_na=None passes all rows to custom
association callbacks unchanged.
handle_na="drop" uses listwise deletion across the whole supplied frame.
handle_na="fill" replaces numeric missing values with zero and nominal missing
values with a collision-free category, without changing caller data. Nominal
columns with missing values become categorical; existing categories and their
order are retained. Other handle_na values raise ValueError.

Relevance scores use frequency weights: N is retained weight mass, not stored
row count. Regression/information scores require N > 2; grouped ANOVA requires
N > the number of positive-mass groups. Integer counts reproduce row replication.
Fractional frequency mass is accepted for scoring, but does not represent literal
replication or establish an F null distribution. Relative/exposure weights are
supported by association coefficients, not given scale-invariant relevance.
The categorical classification U-to-F transform is a ranking heuristic, not an
ANOVA test. Mixed score normalization and ranking policy remain separate.

Built-in Pearson/Spearman, Theil's U and correlation ratio run in one process:
columns are prepared once, numeric pairs share one matrix product, each
categorical pair is one weighted bincount and each categorical column one
sparse product with the numeric block. NumPy/BLAS controls their threading;
n_jobs is validated but does not start workers, whose start-up and data copies
cost more than this work. Custom callables keep the joblib path and active
backend, where n_jobs sets the worker count.

Parallel association helpers preserve original column labels. n_jobs must be a
nonzero integer: joblib resolves negative counts using the active backend and
available CPUs; workers are capped to nonempty pair/column chunks. Results sort
descending with stable ties in callback order. Matrix results have a fresh
RangeIndex; no-pair matrices have row/col/val columns with float values.
"""

import gc
import warnings
from functools import partial
from itertools import chain, combinations, permutations, product

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import scipy.stats as ss
from scipy import sparse
from scipy.spatial.distance import pdist
from sklearn.utils import safe_mask

from .parallel import (
    _compute_matrix_entries,
    _compute_series,
    _effective_n_jobs,
    parallel_df,
    parallel_matrix_entries,
)
from .utils import (
    _is_categorical_dtype,
    create_dtype_dict,
    validate_sample_weight,
    validate_target,
)

_PRECISION = 1e-13

########################
# Redundancy measures
########################

# For computing the redundancy of all the columns with a given series
# R(y, x_i) for i=1,..., N --> a series (y is a fixed, chosen column)
# the main functions are:
# - the series-series computation (two columns)
# - the closure for applying the latter function to all columns of a dataframe
# - the "series" version, using the closure for computing the redundancy with all the cols of the DF
#
# For computing the redundancy matrix all the cols combinations of columns
# R(x_i, x_j) for i, j=1,..., N --> a data frame (either TRIUL if the measure is symmetric
# or the full matrix if asymmetric)
# - the series-series computation (two columns), same as for series case
# - the function looping over a chunk of combinations
# - the parallelization (sending different chunks to different cores and applying the latter function)


def symmetric_function(func):
    func.is_symmetric = True
    return func


def asymmetric_function(func):
    func.is_symmetric = False
    return func


def _is_symmetric(func):
    # functools.partial hides the attributes of the function it wraps.
    while isinstance(func, partial) and not hasattr(func, "is_symmetric"):
        func = func.func
    return getattr(func, "is_symmetric", False)


def create_col_combinations(func, selected_cols):
    """
    Create column combinations or permutations based on the symmetry of the function.

    This function checks if `func` is symmetric. If it is, it creates combinations of `selected_cols`;
    otherwise, it creates permutations.

    Parameters
    ----------
    func : callable
        The function to check for symmetry. Should be decorated with `@symmetric_function`.
        A `functools.partial` has the symmetry of the function it wraps, unless
        it sets its own `is_symmetric`.
    selected_cols : list
        The columns to be combined or permuted.

    Returns
    -------
    list of tuples
        A list of tuples representing column combinations or permutations.
        If `func` is symmetric, combinations of `selected_cols` are returned;
        otherwise, permutations are returned.
    """

    if _is_symmetric(func):
        # If the function is symmetric, use combinations
        return list(combinations(selected_cols, 2)) if selected_cols else []
    else:
        # If the function is not symmetric, use permutations
        return list(permutations(selected_cols, 2)) if selected_cols else []


##################
# CAT-CAT
##################


def weighted_conditional_entropy(x, y, sample_weight=None):
    """
    Computes the weighted conditional entropy between two categorical predictors.

    Parameters
    ----------
    x : pd.Series of shape (n_samples,)
        The predictor vector.
    y : pd.Series of shape (n_samples,)
        The target vector.
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None.

    Returns
    -------
    float
        Weighted conditional entropy.
    """

    x, y, sample_weight = _check_association_pair(x, y, sample_weight)

    px = _category_data(x, sample_weight)
    py = _category_data(y, sample_weight)
    return _conditional_entropies(px, py, sample_weight)[0]


def _category_data(values, weights):
    codes, levels = pd.factorize(values)
    mass = np.bincount(codes, weights=weights, minlength=len(levels))
    probability = mass[mass > 0] / weights.sum()
    entropy = -np.dot(probability, np.log(probability))
    return codes, mass, entropy


# A dense joint table holds one float per pair of levels. It is used while that
# stays within this many floats per row, at most four times the memory of the
# weights; sparser tables sort the observed cell keys instead.
_DENSE_CELLS_PER_ROW = 4


def _conditional_entropies(x, y, weights):
    """Accumulate only observed combinations, sharing work for both directions."""
    xc, xm, _ = x
    yc, ym, _ = y
    keys = xc * len(ym) + yc
    cells = len(xm) * len(ym)
    if cells <= _DENSE_CELLS_PER_ROW * len(keys):
        # The level codes index the table directly, so no sort is needed. Each
        # cell sums its rows in row order, exactly as the sorted path does.
        joint = np.bincount(keys, weights=weights, minlength=cells)
        keys = np.flatnonzero(joint > 0)
        joint = joint[keys]
    else:
        keys, inverse = np.unique(keys, return_inverse=True)
        joint = np.bincount(inverse, weights=weights)
        positive = joint > 0
        joint, keys = joint[positive], keys[positive]
    probability = joint / weights.sum()
    return (
        np.dot(probability, np.log(ym[keys % len(ym)] / joint)),
        np.dot(probability, np.log(xm[keys // len(ym)] / joint)),
    )


def _theil_value(entropy, conditional):
    u = 1.0 if entropy == 0 else (entropy - conditional) / entropy
    if entropy != 0 and (abs(u) < _PRECISION or abs(u - 1.0) < _PRECISION):
        rounded_u = round(u)
        warnings.warn(
            f"Rounded U = {u} to {rounded_u}. This is probably due to floating point precision issues.",
            RuntimeWarning,
        )
        u = rounded_u
    return u


def _prepare_categories(X, columns, weights):
    prepared = {}
    for label in columns:
        values = validate_target(X[label], len(X))
        prepared[label] = _category_data(values, weights)
    return prepared


def _prepare_continuous(X, columns, weights):
    """Weighted block of the numeric columns for correlation ratios.

    Each column is shifted to an observed origin, which keeps large offsets out
    of the sums, then centered on its weighted mean. Returns the block times
    the weights, so zero-weight rows add nothing, and each column's weighted
    sum of squares.
    """
    values = np.array(X[columns].to_numpy(dtype=float), dtype=float, order="F")
    if not np.isfinite(values).all():
        raise ValueError("y must contain finite, nonmissing responses.")
    return _ratio_parts(values, weights)


def _ratio_parts(values, weights):
    """Center a column-major float block we own, in place; return it times the
    weights, and each column's weighted sum of squares.

    Every column takes the same contiguous reductions, so duplicate and
    opposite columns score exactly alike. The result is row-major: SciPy's
    sparse product would otherwise copy it for every categorical column.
    """
    zero = weights == 0
    values -= values[np.flatnonzero(~zero)[0]].copy()
    # A zero-weight row far from the origin can overflow to infinity, and zero
    # times infinity is NaN: such rows count for nothing, so zero them.
    values[zero] = 0.0
    squares = np.empty(values.shape[1])
    total = weights.sum()
    for start in range(0, values.shape[1], _COLUMN_BLOCK):
        block = values[:, start : start + _COLUMN_BLOCK]
        block -= np.sum(weights[:, None] * block, axis=0) / total
        squares[start : start + _COLUMN_BLOCK] = np.sum(
            weights[:, None] * block * block, axis=0
        )
        block *= weights[:, None]
    return np.ascontiguousarray(values), squares


def _ratio_values(category, weighted, squares):
    """Correlation ratio of one nominal variable with each prepared column.

    One sparse product of the level indicators and the weighted block gives
    every column's group sums: eta squared is the between-group sum of squares
    over the total. Constant columns score zero.
    """
    codes, mass, _ = category
    indicators = sparse.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))),
        shape=(len(mass), len(codes)),
    )
    sums = indicators @ weighted
    # sum**2 / mass, as (sum / sqrt(mass))**2 so that the magnitude stays that
    # of the weights instead of their square; a level without weight has a
    # zero sum and stays zero. In place: sums has one row per level.
    np.divide(sums, np.sqrt(mass)[:, None], out=sums, where=mass[:, None] > 0)
    sums **= 2
    between = sums.sum(axis=0)
    ratio = np.divide(between, squares, out=np.zeros_like(squares), where=squares != 0)
    # Rounding can push the between-group share of a perfect split past one.
    return np.sqrt(np.clip(ratio, 0.0, 1.0))


def _ratio_value(category, values, weights):
    """Correlation ratio of a nominal variable and one finite numeric vector."""
    weighted, squares = _ratio_parts(np.array(values, dtype=float)[:, None], weights)
    return _ratio_values(category, weighted, squares)[0]


def _pair_frame(pairs, values):
    """Long table of both directions of each pair, sorted by value (stable)."""
    left = [pair[0] for pair in pairs]
    right = [pair[1] for pair in pairs]
    rows, cols = [None] * (2 * len(pairs)), [None] * (2 * len(pairs))
    rows[0::2], rows[1::2] = left, right
    cols[0::2], cols[1::2] = right, left
    # Lists, not object arrays, so pandas infers label dtypes as before.
    frame = pd.DataFrame({"row": rows, "col": cols, "val": np.repeat(values, 2)})
    return frame.sort_values("val", ascending=False, kind="stable").reset_index(
        drop=True
    )


def _categorical_matrix(X, pairs, weights, n_jobs, kind):
    # Built-in statistics run in this process: worker start-up and copies of
    # the prepared data cost more than the vectorized work. n_jobs is validated.
    _effective_n_jobs(n_jobs, len(pairs))
    if not pairs:
        return pd.DataFrame(columns=["row", "col", "val"]).astype({"val": float})
    if kind == "nom-nom":
        columns = list(dict.fromkeys(chain.from_iterable(pairs)))
        categories = _prepare_categories(X, columns, weights)
        # Each joint is evaluated once, for both directions.
        values = {}
        for left, right in pairs:
            if (left, right) not in values:
                hx_y, hy_x = _conditional_entropies(
                    categories[left], categories[right], weights
                )
                values[left, right] = _theil_value(categories[left][2], hx_y)
                values[right, left] = _theil_value(categories[right][2], hy_x)
        frame = pd.DataFrame(
            [(left, right, values[left, right]) for left, right in pairs],
            columns=["row", "col", "val"],
        )
        return frame.sort_values("val", ascending=False, kind="stable").reset_index(
            drop=True
        )
    nominal = list(dict.fromkeys(pair[0] for pair in pairs))
    numeric = list(dict.fromkeys(pair[1] for pair in pairs))
    categories = _prepare_categories(X, nominal, weights)
    weighted, squares = _prepare_continuous(X, numeric, weights)
    table = np.vstack(
        [_ratio_values(categories[label], weighted, squares) for label in nominal]
    )
    row = {label: i for i, label in enumerate(nominal)}
    col = {label: j for j, label in enumerate(numeric)}
    values = table[[row[p[0]] for p in pairs], [col[p[1]] for p in pairs]]
    # Column labels index the result as-is; 0 and "" are valid labels.
    return _pair_frame(pairs, values)


def _categorical_series(X, target, columns, weights, n_jobs, kind):
    _effective_n_jobs(n_jobs, len(columns))
    selected = list(dict.fromkeys([*columns, target]))
    dtypes = create_dtype_dict(X[selected], dic_keys="dtypes")
    labels = X[columns].columns
    if kind == "nom-nom":
        categories = _prepare_categories(X, selected, weights)
        values = []
        for label in columns:
            conditional = _conditional_entropies(
                categories[label], categories[target], weights
            )[0]
            values.append(_theil_value(categories[label][2], conditional))
    elif target in dtypes["cat"]:
        # One nominal target against every numeric predictor at once.
        categories = _prepare_categories(X, [target], weights)
        weighted, squares = _prepare_continuous(X, list(columns), weights)
        values = _ratio_values(categories[target], weighted, squares)
    else:
        categories = _prepare_categories(X, list(columns), weights)
        weighted, squares = _prepare_continuous(X, [target], weights)
        values = [
            _ratio_values(categories[label], weighted, squares)[0] for label in columns
        ]
    return (
        pd.Series(values, index=labels, dtype=float)
        .fillna(0.0)
        .sort_values(ascending=False, kind="stable")
    )


@asymmetric_function
def weighted_theils_u(x, y, sample_weight=None, as_frame=False):
    """
    Computes the weighted Theil's U statistic between two categorical predictors.

    Parameters
    ----------
    x : pd.Series of shape (n_samples,)
        The predictor vector.
    y : pd.Series of shape (n_samples,)
        The target vector.
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None.
    as_frame : bool
        Return output as a dataframe or a float.

    Returns
    -------
    pd.DataFrame or float
        Predictor names and value of the Theil's U statistic.

    Notes
    -----
    U(x, y) is one when x has zero entropy, including a constant x. This
    association convention does not make a constant predictor relevant.
    """

    x, y, sample_weight = _check_association_pair(x, y, sample_weight)

    px, py = _category_data(x, sample_weight), _category_data(y, sample_weight)
    conditional = _conditional_entropies(px, py, sample_weight)[0]
    u = _theil_value(px[2], conditional)

    # Return as DataFrame or float
    if as_frame:
        return pd.DataFrame({"row": [x.name], "col": [y.name], "val": [u]})
    else:
        return u


def theils_u_matrix(X, sample_weight=None, n_jobs=1, handle_na="drop"):
    """theils_u_matrix theils_u_matrix computes the weighted Theil's U statistic for
    categorical-categorical association. This is an asymmetric coefficient: U(x,y) != U(y,x)
    U(x, y) means the uncertainty of x given y: value is on the range of [0,1] -
    where 0 means y provides no information about x, and 1 means y provides full information about x

    Category codes and marginal weights are prepared once, in one process. Each
    pair's joint weights are one bincount over its level codes, shared between
    directions; a pair with more level combinations than four per row sorts its
    observed combinations instead of allocating the full table.

    Parameters
    ----------
    X :  array-like of shape (n_samples, n_features)
        predictor dataframe
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        Validated nonzero integer; the statistic runs in one process.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.DataFrame
        The Theil's U matrix in a tidy (long) format.
    """

    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)

    # Cramer's V only for categorical columns
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")
    cat_cols = dtypes_dic["cat"]

    _effective_n_jobs(n_jobs, len(cat_cols))
    if len(cat_cols) >= 2:
        return _categorical_matrix(
            X, list(permutations(cat_cols, 2)), sample_weight, n_jobs, "nom-nom"
        )
    return None


def theils_u_series(X, target, sample_weight=None, n_jobs=1, handle_na="drop"):
    """theils_u_series computes the weighted Theil's U statistic for
    categorical-categorical association. This is an asymmetric coefficient: U(x,y) != U(y,x)
    U(x, y) means the uncertainty of x given y: value is on the range of [0,1] -
    where 0 means y provides no information about x, and 1 means y provides full information about x

    Category codes and marginal weights are prepared once, in one process. Each
    pair's joint weights are one bincount over its level codes, shared between
    directions; a pair with more level combinations than four per row sorts its
    observed combinations instead of allocating the full table.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    target : str or int
        the predictor name or index with which to compute association
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        Validated nonzero integer; the statistic runs in one process.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.Series
        The Theil's U series.
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    col_dtypes_dic = create_dtype_dict(X)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    if col_dtypes_dic[target] != "cat":
        raise TypeError("the target column is not categorical")

    # Cramer's V only for categorical columns
    cat_cols = dtypes_dic["cat"]

    _effective_n_jobs(n_jobs, len(cat_cols))
    if cat_cols:
        return _categorical_series(
            X, target, cat_cols, sample_weight, n_jobs, "nom-nom"
        )
    return None


@symmetric_function
def cramer_v(x, y, sample_weight=None, as_frame=False):
    """
    Computes the weighted V statistic of two categorical predictors.

    Parameters
    ----------
    x : pd.Series of shape (n_samples,)
        The first categorical predictor.
    y : pd.Series of shape (n_samples,)
        The second categorical predictor, order doesn't matter, symmetrical association.
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None.
    as_frame : bool
        Return output as a DataFrame or a float.

    Returns
    -------
    pd.DataFrame or float
        Single row DataFrame with the predictor names and the statistic value, or the statistic as a float.
    """

    x, y, sample_weight = _check_association_pair(x, y, sample_weight)

    weighted_tab = pd.crosstab(
        x.to_numpy(), y.to_numpy(), sample_weight, aggfunc="sum"
    ).fillna(0)
    weighted_tab = weighted_tab.loc[
        weighted_tab.sum(axis=1) > 0, weighted_tab.sum(axis=0) > 0
    ]
    if min(weighted_tab.shape) < 2:
        raise ValueError(
            "Cramer's V requires at least two positive-mass categories per variable."
        )
    chi2 = ss.chi2_contingency(weighted_tab, correction=False)[0]
    tot_weight = sample_weight.sum()
    phi2 = chi2 / tot_weight
    r, k = weighted_tab.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (tot_weight - 1))
    rcorr = r - ((r - 1) ** 2) / (tot_weight - 1)
    kcorr = k - ((k - 1) ** 2) / (tot_weight - 1)
    v = np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))

    if as_frame:
        x_name = x.name if x.name is not None else "var1"
        y_name = y.name if y.name is not None else "var2"
        return pd.DataFrame(
            {"row": [x_name, y_name], "col": [y_name, x_name], "val": [v, v]}
        )
    else:
        return v


def cramer_v_matrix(X, sample_weight=None, n_jobs=1, handle_na="drop"):
    """cramer_v_matrix computes the weighted Cramer's V statistic for
    categorical-categorical association. This is a symmetric coefficient: V(x,y) = V(y,x)

    It uses the corrected Cramer's V statistics, itself based on the chi2 contingency
    table. The computation is embarrassingly parallel and is distributed on available cores.
    Moreover, the statistic is computed for the unique combinations only and returned in a
    tidy (long) format.

    Parameters
    ----------
    X :  array-like of shape (n_samples, n_features)
        predictor dataframe
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        the number of cores to use for the computation, by default 1
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.DataFrame
        The Cramer's V matrix (lower triangular) in a tidy (long) format.
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    # Cramer's V only for categorical columns
    # in GLM supposed to be all the columns
    cat_cols = dtypes_dic["cat"]

    if cat_cols and (len(cat_cols) >= 2):
        # explicitly store the unique 2-combinations of column names
        comb_list = [comb for comb in combinations(cat_cols, 2)]
        _cramer_v_matrix_entries = partial(_compute_matrix_entries, func_xyw=cramer_v)
        lst = parallel_matrix_entries(
            func=_cramer_v_matrix_entries,
            df=X,
            comb_list=comb_list,
            sample_weight=sample_weight,
            n_jobs=n_jobs,
        )
        return lst
    else:
        return None


def cramer_v_series(X, target, sample_weight=None, n_jobs=1, handle_na="drop"):
    """cramer_v_series computes the weighted Cramer's V statistic for
    categorical-categorical association. This is a symmetric coefficient: V(x,y) = V(y,x)

    It uses the corrected Cramer's V statistics, itself based on the chi2 contingency
    table. The computation is embarrassingly parallel and is distributed on available cores.
    Moreover, the statistic is computed for the unique combinations only and returned in a
    tidy (long) format.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    target : str or int
        the predictor name or index with which to compute association
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        the number of cores to use for the computation, by default 1
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.Series
        The Cramer's V series
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    col_dtypes_dic = create_dtype_dict(X)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    if col_dtypes_dic[target] != "cat":
        raise TypeError("the target column is not categorical")

    # Cramer's V only for categorical columns
    cat_cols = dtypes_dic["cat"]

    if cat_cols:
        X = X[cat_cols]
        # parallelize jobs
        _cramer_v = partial(_compute_series, func_xyw=cramer_v)
        lst = parallel_df(
            func=_cramer_v,
            df=X[cat_cols],
            series=X[target],
            sample_weight=sample_weight,
            n_jobs=n_jobs,
        )
        # concatenate the results
        # v_df_list = list(chain(*v_df_list))
        return lst  # pd.concat(lst)
    else:
        return None


def _weighted_correlation_ratio(*args):
    """Calculates the Correlation Ratio (sometimes marked by the greek letter Eta)
    for categorical-continuous association.
    Answers the question - given a continuous value of a measurement, is it
    possible to know which category is it associated with?
    Value is in the range [0,1], where 0 means a category cannot be determined
    by a continuous measurement, and 1 means a category can be determined with
    absolute certainty.

    Based on the scikit-learn implementation of the unweighted version.

    Returns
    -------
    float
        value of the correlation ratio
    """
    # Convert to float array and compute weights
    args = _check_weighted_groups(args)
    ssbn, sswn = _weighted_group_sums(args)
    sstot = ssbn + sswn
    return np.array([np.sqrt(ssbn / sstot) if sstot != 0 else 0.0])


@symmetric_function
def correlation_ratio(x, y, sample_weight=None, as_frame=False):
    """Compute the weighted correlation ratio. The association between a continuous predictor (y)
    and a categorical predictor (x). It can be weighted.

    Parameters
    ----------
    x : pd.Series of shape (n_samples,)
        The categorical predictor vector
    y : pd.Series of shape (n_samples,)
        The continuous predictor
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    as_frame: bool
        return output as a dataframe or a float

    Returns
    -------
    float
        value of the correlation ratio
    """
    if not (isinstance(x, pd.Series) and isinstance(y, pd.Series)):
        raise TypeError(
            f"Both x and y must be pandas Series. The type of x: {type(x)} and The type of y: {type(y)}"
        )

    x, y, sample_weight = _check_association_pair(x, y, sample_weight)

    # Determine the categorical and continuous variables
    if _is_categorical_dtype(x.dtype):
        categorical, continuous = x, y
    elif _is_categorical_dtype(y.dtype):
        categorical, continuous = y, x
    else:
        raise TypeError(
            "One of the series must be categorical and the other numerical."
        )

    categories = _category_data(categorical, sample_weight)
    v = _ratio_value(categories, continuous.to_numpy(dtype=float), sample_weight)

    # Format the result
    if as_frame:
        x_name = x.name if x.name is not None else "var1"
        y_name = y.name if y.name is not None else "var2"
        return pd.DataFrame(
            {"row": [x_name, y_name], "col": [y_name, x_name], "val": [v, v]}
        )
    else:
        return v


def correlation_ratio_matrix(X, sample_weight=None, n_jobs=1, handle_na="drop"):
    """correlation_ratio_matrix computes the weighted Correlation Ratio for
    categorical-numerical association. This is a symmetric coefficient: CR(x,y) = CR(y,x)

    Category codes and marginal weights are prepared once, in one process. Each
    categorical column's weighted group sums for every numeric column come from
    one sparse product; eta squared is their between-group sum of squares over
    the total.

    Parameters
    ----------
    X :  array-like of shape (n_samples, n_features)
        predictor dataframe
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        Validated nonzero integer; the statistic runs in one process.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.DataFrame
        The correlation ratio matrix (lower triangular) in a tidy (long) format.
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)

    # Cramer's V only for categorical columns
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")
    cat_cols = dtypes_dic["cat"]
    num_cols = dtypes_dic["num"]

    _effective_n_jobs(n_jobs, len(cat_cols) * len(num_cols))
    if cat_cols and num_cols:
        return _categorical_matrix(
            X, list(product(cat_cols, num_cols)), sample_weight, n_jobs, "nom-num"
        )
    return None


def correlation_ratio_series(X, target, sample_weight=None, n_jobs=1, handle_na="drop"):
    """correlation_ratio_series computes the weighted correlation ration for
    categorical-numerical association. This is a symmetric coefficient: CR(x,y) = CR(y,x)

    Category codes and marginal weights are prepared once, in one process. Each
    categorical column's weighted group sums for every numeric column come from
    one sparse product; eta squared is their between-group sum of squares over
    the total.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    target : str or int
        the predictor name or index with which to compute association
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        Validated nonzero integer; the statistic runs in one process.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.Series
        The Correlation ratio series (lower triangular) in a tidy (long) format.
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    col_dtypes_dic = create_dtype_dict(X)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    if col_dtypes_dic[target] == "cat":
        # if the target is categorical, pick only num predictors
        pred_list = dtypes_dic["num"]
    else:
        # if the target is numerical, the 2nd pred should be categorical
        pred_list = dtypes_dic["cat"]

    _effective_n_jobs(n_jobs, len(pred_list))
    if pred_list:
        return _categorical_series(
            X, target, pred_list, sample_weight, n_jobs, "nom-num"
        )
    return None


def wm(x, w):
    """wm computes the weighted mean

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        the target array
    w : array-like of shape (n_samples,)
        the sample weights array

    Returns
    -------
    float
        weighted mean
    """
    x = validate_target(x, np.size(x)).to_numpy(dtype=float)
    w = validate_sample_weight(w, len(x))
    if w is None:
        w = np.ones(len(x))
    return np.sum(x * w) / np.sum(w)


def wcov(x, y, w):
    """wcov computes the weighted covariance

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        the predictor 1 array
    y : array-like of shape (n_samples,)
        the predictor 2 array
    w : array-like of shape (n_samples,)
        the sample weights array

    Returns
    -------
    float
        weighted covariance
    """
    x, y, w = _check_association_pair(x, y, w)
    data = _center_numeric(
        pd.concat([x.reset_index(drop=True), y.reset_index(drop=True)], axis=1),
        w,
        "pearson",
    )
    return np.dot(w * data[:, 0], data[:, 1]) / w.sum()


def wcorr(x, y, w):
    """wcov computes the weighted Pearson correlation coefficient

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        the predictor 1 array
    y : array-like of shape (n_samples,)
        the predictor 2 array
    w : array-like of shape (n_samples,)
        the sample weights array

    Returns
    -------
    float
        weighted correlation coefficient
    """
    return weighted_corr(x, y, w, method="pearson")


def wrank(x, w):
    """wrank computes the weighted rank

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        the target array
    w : array-like of shape (n_samples,)
        the sample weights array

    Returns
    -------
    np.ndarray
        Weighted ranks with the original length. Zero-weight rows do not affect
        positive-weight ties; zero-only groups receive preceding cumulative mass.
    """
    x = validate_target(x, np.size(x)).to_numpy()
    w = validate_sample_weight(w, len(x))
    if w is None:
        w = np.ones(len(x))
    return _weighted_rank(x, w)


def _weighted_rank(x, w):
    """Keep zero-weight rows without letting them change positive-weight ties."""
    _, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=w)
    counts = np.bincount(inverse, weights=w > 0)
    average = np.divide(mass, counts, out=np.zeros_like(mass), where=counts > 0)
    ranks = np.cumsum(mass) - mass + (counts + 1) / 2 * average
    return ranks[inverse]


def _has_infinity(values):
    if values.dtype.kind in "fc":
        return bool(np.isinf(values).any())
    if values.dtype.kind == "O":
        return bool(pd.Series(values).isin([np.inf, -np.inf]).any())
    return False


def _center_numeric(X, weights, method):
    """Convert once, rank once per column, and center in place before products.

    Returns a new column-major float block, so each column is contiguous.
    """
    if method == "pearson":
        # One copy that this function owns, centered in place below.
        data = np.array(X.to_numpy(dtype=float), dtype=float, order="F")
        if not np.isfinite(data).all():
            raise ValueError("y must contain finite, nonmissing responses.")
    else:
        if X.isna().to_numpy().any():
            raise ValueError("y must contain finite, nonmissing responses.")
        data = np.empty(X.shape, order="F")
        for i in range(X.shape[1]):
            values = X.iloc[:, i].to_numpy()
            if _has_infinity(values):
                raise ValueError("y must contain finite, nonmissing responses.")
            # Rank original values to preserve large integers and comparable labels.
            data[:, i] = _weighted_rank(values, weights)
    return _center_columns(data, weights)


# Columns per block when weighting a block for its column sums: the temporary
# stays a small slice of the data.
_COLUMN_BLOCK = 64


def _center_columns(data, weights):
    """Center each column of a float block we own, in place, on its weighted mean."""
    # Subtract an observed origin before the mean to protect large offsets.
    data -= data[np.flatnonzero(weights > 0)[0]].copy()
    # Every column gets the same contiguous reduction, so exact duplicates and
    # opposites stay exact; blocks bound the weighted temporary.
    total = weights.sum()
    for start in range(0, data.shape[1], _COLUMN_BLOCK):
        block = data[:, start : start + _COLUMN_BLOCK]
        block -= np.sum(weights[:, None] * block, axis=0) / total
    return data


def _numeric_correlation(centered, weights, target=None):
    """A matrix product for matrices; a matrix-vector product for series.

    Without a target, ``centered`` is scaled in place by the root weights.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if target is None:
            centered *= np.sqrt(weights)[:, None]
            products = centered.T @ centered
            squares = np.diag(products)
            values = products / np.sqrt(squares[:, None] * squares)
        else:
            squares = weights @ (centered * centered)
            target_square = np.dot(weights, target * target)
            values = centered.T @ (weights * target) / np.sqrt(squares * target_square)
            # MRMR gives exact duplicates a full penalty; reduction order must not weaken it.
            defined = (squares > 0) & (target_square > 0)
            values[defined & np.all(centered == target[:, None], axis=0)] = 1.0
            values[defined & np.all(centered == -target[:, None], axis=0)] = -1.0

    return np.clip(values, -1.0, 1.0)


def _numeric_series(X, target, columns, weights, n_jobs, method):
    _effective_n_jobs(n_jobs, len(columns))
    selected = list(columns)
    if target not in selected:
        selected.append(target)
    centered = _center_numeric(X[selected], weights, method)
    values = _numeric_correlation(
        centered[:, : len(columns)], weights, centered[:, selected.index(target)]
    )
    return (
        pd.Series(values, index=X[columns].columns)
        .fillna(0.0)
        .sort_values(ascending=False, kind="stable")
    )


def _numeric_matrix(X, pairs, weights, n_jobs, method):
    _effective_n_jobs(n_jobs, len(pairs))
    if not pairs:
        return pd.DataFrame(columns=["row", "col", "val"]).astype({"val": float})
    columns = list(dict.fromkeys(chain.from_iterable(pairs)))
    centered = _center_numeric(X[columns], weights, method)
    values = _numeric_correlation(centered, weights)
    positions = {label: i for i, label in enumerate(columns)}
    # Both directions take the (left, right) entry of the product.
    values = values[
        [positions[pair[0]] for pair in pairs], [positions[pair[1]] for pair in pairs]
    ]
    return _pair_frame(pairs, values)


def wspearman(x, y, w):
    """wcov computes the weighted Spearman correlation coefficient

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        the perdictor 1 array
    y : array-like of shape (n_samples,)
        the perdictor 2 array
    w : array-like of shape (n_samples,)
        the sample weights array

    Returns
    -------
    float
        Spearman weighted correlation coefficient
    """
    return weighted_corr(x, y, w, method="spearman")


@symmetric_function
def weighted_corr(x, y, sample_weight=None, as_frame=False, method="spearman"):
    """weighted_corr computes the weighted correlation coefficient (Pearson or Spearman)

    Parameters
    ----------
    x : pd.Series of shape (n_samples,)
        The categorical predictor vector
    y : pd.Series of shape (n_samples,)
        The continuous predictor
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    as_frame: bool
        return output as a dataframe or a float
    method : str
        either "spearman" or "pearson", by default "pearson"

    Returns
    -------
    float or pd.DataFrame
        weighted correlation coefficient
    """
    x, y, sample_weight = _check_association_pair(x, y, sample_weight)

    data = pd.concat([x.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    centered = _center_numeric(data, sample_weight, method)
    c = _numeric_correlation(centered[:, :1], sample_weight, centered[:, 1])[0]

    if as_frame:
        x_name = x.name if isinstance(x, pd.Series) else "var"
        y_name = y.name if isinstance(y, pd.Series) else "target"
        return pd.DataFrame(
            {"row": [x_name, y_name], "col": [y_name, x_name], "val": [c, c]}
        )
    else:
        return c


def wcorr_series(
    X, target, sample_weight=None, n_jobs=1, handle_na="drop", method="spearman"
):
    """wcorr_series computes the weighted correlation coefficient (Pearson or Spearman) for
    continuous-continuous association. This is an symmetric coefficient: corr(x,y) = corr(y,x)

    Numeric products use NumPy/BLAS, which controls native threading. n_jobs is
    validated but does not launch joblib workers. Spearman ranks each column once;
    series calculations use only matrix-vector products.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    target : str or int
        the predictor name or index with which to compute association
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        Validated worker count; numeric threading is controlled by NumPy/BLAS.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.
    method : str
        either "spearman" or "pearson", by default "spearman"

    Returns
    -------
    pd.Series
        The weighted correlation series.
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    col_dtypes_dic = create_dtype_dict(X)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    if col_dtypes_dic[target] == "cat":
        raise TypeError("the target column is categorical")

    num_cols = dtypes_dic["num"]
    _effective_n_jobs(n_jobs, len(num_cols))
    if num_cols:
        return _numeric_series(X, target, num_cols, sample_weight, n_jobs, method)
    return None


def wcorr_matrix(X, sample_weight=None, n_jobs=1, handle_na="drop", method="spearman"):
    """wcorr_matrix computes the weighted correlation statistic for
    (Pearson or Spearman) for continuous-continuous association.
    This is an symmetric coefficient: corr(x,y) = corr(y,x)

    Numeric products use NumPy/BLAS, which controls native threading. n_jobs is
    validated but does not launch joblib workers. Spearman ranks each column once;
    series calculations use only matrix-vector products.

    Parameters
    ----------
    X :  array-like of shape (n_samples, n_features)
        predictor dataframe
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        Validated worker count; numeric threading is controlled by NumPy/BLAS.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.
    method : str
        either "spearman" or "pearson"

    Returns
    -------
    pd.DataFrame
        Both directions of each distinct numeric pair, sorted by val descending
        with stable pair-order ties. No diagonal entries are included. A single
        numeric column returns an empty row/col/val frame.
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    num_cols = dtypes_dic["num"]
    _effective_n_jobs(n_jobs, len(num_cols))
    if num_cols:
        return _numeric_matrix(
            X, list(combinations(num_cols, 2)), sample_weight, n_jobs, method
        )
    return None


def weighted_correlation_1cpu(X, sample_weight=None, handle_na="drop"):
    """Compute the square weighted Pearson matrix using NumPy linear algebra.

    NumPy/BLAS controls native threading.

    Parameters
    ----------
    X :  array-like of shape (n_samples, n_features)
        predictor dataframe
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.DataFrame
        The square weighted Pearson correlation matrix, including its diagonal.
    """
    # sanity checks
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    numeric_cols = dtypes_dic["num"]

    if numeric_cols:
        data = X[numeric_cols]
        centered = _center_numeric(data, sample_weight, "pearson")
        return pd.DataFrame(
            _numeric_correlation(centered, sample_weight),
            index=data.columns,
            columns=data.columns,
        )
    return None


#################################
# association
# cat-cat + cat-cont + cont-cont
#################################


_DEFAULT_NUM_NUM_ASSOC = partial(weighted_corr, method="spearman")


def association_series(
    X,
    target,
    features=None,
    sample_weight=None,
    nom_nom_assoc=weighted_theils_u,
    num_num_assoc=_DEFAULT_NUM_NUM_ASSOC,
    nom_num_assoc=correlation_ratio,
    normalize=False,
    n_jobs=1,
    handle_na="drop",
):
    """
    Computes the association series for different types of predictors.

    This function calculates the association between the specified `target` and other predictors in `X`.
    It supports different types of associations: nominal-nominal, numerical-numerical, and nominal-numerical.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Predictor dataframe.
    target : str or int
        The predictor name or index with which to compute the association.
    features : list-like of column labels, optional
        Features with which to compute the association. If None, all features in X are used.
    sample_weight : array-like, shape (n_samples,), optional
        The weight vector, by default None.
    nom_nom_assoc : callable
        Function to compute the nominal-nominal (categorical-categorical) association.
        It should take two pd.Series and an optional weight array, and return a single number.
    num_num_assoc : callable
        Function to compute the numerical-numerical association.
        It should take two pd.Series and return a single number.
    nom_num_assoc : callable
        Function to compute the nominal-numerical association.
        It should take two pd.Series and return a single number.
    normalize : bool, optional
        Whether to normalize the scores or not. If True, scores are normalized to the range [0, 1].
    n_jobs : int, optional
        Worker count for custom callables, by default 1. Built-in measures
        validate it and run in one process.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.Series
        A series with all the association values with the target column, sorted in descending order.

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn import datasets
    >>> iris = datasets.load_iris()
    >>> X = pd.DataFrame(iris.data, columns=iris.feature_names)
    >>> association_series(X, 'sepal length (cm)', num_num_assoc=my_num_num_function)

    Notes
    -----
    The function dynamically selects the appropriate association method based on the data types
    of the target and other predictors. For numerical-numerical associations,
    it uses `num_num_assoc`; for nominal-nominal, `nom_nom_assoc`; and for nominal-numerical, `nom_num_assoc`.
    """
    # Input validation and preprocessing
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    if features is not None:
        if isinstance(features, str) or not pd.api.types.is_list_like(features):
            raise TypeError("features must be a list-like of column labels.")
        features = list(features)
        if target in features or len(set(features)) < len(features):
            raise ValueError("features must be distinct labels other than the target.")
        data = X[features + [target]]
    else:
        data = X.copy()

    # Determine the data types
    dtypes_dic = create_dtype_dict(data, dic_keys="dtypes")

    # Compute associations based on data types
    if len(dtypes_dic["num"]) == len(data.columns):
        assoc_series = _callable_association_series_fn(
            num_num_assoc, data, target, sample_weight, n_jobs, "num-num"
        )
    elif len(dtypes_dic["cat"]) == len(data.columns):
        assoc_series = _callable_association_series_fn(
            nom_nom_assoc, data, target, sample_weight, n_jobs, "nom-nom"
        )
    else:
        assoc_series = _callable_association_series_fn(
            nom_num_assoc, data, target, sample_weight, n_jobs, "nom-num"
        )

        # Additional association for target-specific types
        if target in dtypes_dic["num"]:
            assoc_series_complement = _callable_association_series_fn(
                num_num_assoc, data, target, sample_weight, n_jobs, "num-num"
            )
            assoc_series = pd.concat([assoc_series, assoc_series_complement])
        elif target in dtypes_dic["cat"]:
            assoc_series_complement = _callable_association_series_fn(
                nom_nom_assoc, data, target, sample_weight, n_jobs, "nom-nom"
            )
            assoc_series = pd.concat([assoc_series, assoc_series_complement])

    # Normalize if required
    if normalize:
        assoc_series = (assoc_series - assoc_series.min()) / np.ptp(assoc_series)

    return assoc_series.sort_values(ascending=False, kind="stable")


def association_matrix(
    X,
    sample_weight=None,
    nom_nom_assoc=weighted_theils_u,
    num_num_assoc=weighted_corr,
    nom_num_assoc=correlation_ratio,
    n_jobs=1,
    handle_na="drop",
):
    """
    Computes the association matrix for continuous-continuous, categorical-continuous,
    and categorical-categorical predictors using specified callable functions.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Predictor dataframe.
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None.
    nom_nom_assoc : callable
        Function to compute the categorical-categorical association.
    num_num_assoc : callable
        Function to compute the numerical-numerical association.
    nom_num_assoc : callable
        Function to compute the categorical-numerical association.
    n_jobs : int, optional
        Worker count for custom callables, by default 1. Built-in measures
        validate it and run in one process.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.DataFrame
        The association matrix.
    """
    # Input validation and preprocessing
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    n_cat_cols = len(dtypes_dic["cat"])
    n_num_cols = len(dtypes_dic["num"])

    df_to_concat = []

    # Numerical-Numerical Associations
    if n_num_cols >= 2:
        w_num_num = _callable_association_matrix_fn(
            assoc_fn=num_num_assoc,
            X=X,
            sample_weight=sample_weight,
            n_jobs=n_jobs,
            kind="num-num",
        )
        df_to_concat.append(w_num_num)

    # Categorical-Numerical Associations
    if n_num_cols >= 1 and n_cat_cols >= 1:
        w_nom_num = _callable_association_matrix_fn(
            assoc_fn=nom_num_assoc,
            X=X,
            sample_weight=sample_weight,
            n_jobs=n_jobs,
            kind="nom-num",
        )
        df_to_concat.append(w_nom_num)

    # Categorical-Categorical Associations
    if n_cat_cols >= 2:
        w_nom_nom = _callable_association_matrix_fn(
            assoc_fn=nom_nom_assoc,
            X=X,
            sample_weight=sample_weight,
            n_jobs=n_jobs,
            kind="nom-nom",
        )
        df_to_concat.append(w_nom_nom)

    if not df_to_concat:
        return parallel_matrix_entries(
            _compute_matrix_entries, X, [], sample_weight, n_jobs
        )
    return pd.concat(df_to_concat, ignore_index=True)


def _builtin_numeric_method(func):
    if func is weighted_corr:
        return "spearman"
    if (
        isinstance(func, partial)
        and func.func is weighted_corr
        and not func.args
        and set(func.keywords) == {"method"}
        and func.keywords["method"] in ("pearson", "spearman")
    ):
        return func.keywords["method"]
    return None


def _callable_association_series_fn(
    assoc_fn, X, target, sample_weight=None, n_jobs=1, kind="nom-nom"
):
    """_callable_association_series_fn private function, utility for computing association series
    for a callable custom association

    Parameters
    ----------
    assoc_fn : callable
        a function which receives two `pd.Series` (and optionally a weight array) and returns a single number
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    target : str or int
        the predictor name or index with which to compute association
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        the number of cores to use for the computation, by default 1
    kind : str
        kind of association, either 'num-num' or 'nom-nom' or 'nom-num'

    Returns
    -------
    pd.Series
        the association series

    Raises
    ------
    ValueError
        if kind is not 'num-num' or 'nom-nom' or 'nom-num'
    """
    # X and weights were validated by association_series with its row policy.
    # Validate 'kind' parameter
    valid_kinds = ["num-num", "nom-nom", "nom-num"]
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}")

    # Create dtype dictionaries
    col_dtypes_dic = create_dtype_dict(X)
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    # Determine predictor list based on 'kind'
    if kind in ["nom-nom", "nom-num"]:
        if kind == "nom-nom" and col_dtypes_dic[target] != "cat":
            raise TypeError(
                "Target column is not categorical for 'nom-nom' association"
            )
        pred_list = (
            dtypes_dic["cat"]
            if kind == "nom-nom"
            else dtypes_dic["num"]
            if col_dtypes_dic[target] == "cat"
            else dtypes_dic["cat"]
        )
    else:  # kind == 'num-num'
        pred_list = dtypes_dic["num"]

    # Return None if no predictors are available
    if not pred_list:
        return None

    method = _builtin_numeric_method(assoc_fn)
    if method is not None and kind == "num-num":
        return _numeric_series(X, target, pred_list, sample_weight, n_jobs, method)

    if (assoc_fn is weighted_theils_u and kind == "nom-nom") or (
        assoc_fn is correlation_ratio and kind == "nom-num"
    ):
        return _categorical_series(X, target, pred_list, sample_weight, n_jobs, kind)

    # Setup parallel computation
    _assoc_fn = partial(_compute_series, func_xyw=assoc_fn)
    return parallel_df(
        func=_assoc_fn,
        df=X[pred_list],
        series=X[target],
        sample_weight=sample_weight,
        n_jobs=n_jobs,
    )


def _callable_association_matrix_fn(
    assoc_fn, X, sample_weight=None, n_jobs=1, kind="nom-nom", cols_comb=None
):
    """_callable_association_matrix_fn private function, utility for computing association matrix
    for a callable custom association

    Parameters
    ----------
    assoc_fn : callable
        a function which receives two `pd.Series` (and optionally a weight array) and returns a single number
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        the number of cores to use for the computation, by default -1
    kind : str
        kind of association, either 'num-num' or 'nom-nom' or 'nom-num'
    cols_comb : list of 2-uple of str, optional
        combination of column names (list of 2-uples of strings)

    Returns
    -------
    pd.DataFrame
        the association matrix
    """
    # Validate 'kind' parameter
    valid_kinds = ["num-num", "nom-nom", "nom-num"]
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}")

    # Create dtype dictionaries
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    # Determine column combinations based on 'kind' and 'cols_comb'
    if cols_comb is None:
        if kind == "num-num":
            selected_cols = dtypes_dic["num"]
            cols_comb = create_col_combinations(assoc_fn, selected_cols)
        elif kind == "nom-nom":
            selected_cols = dtypes_dic["cat"]
            cols_comb = create_col_combinations(assoc_fn, selected_cols)
        elif kind == "nom-num":
            # cols_comb = create_col_combinations(assoc_fn, selected_cols)
            cols_comb = list(product(dtypes_dic["cat"], dtypes_dic["num"]))

    # Return None if no column combinations are available
    if not cols_comb:
        return None

    method = _builtin_numeric_method(assoc_fn)
    if method is not None and kind == "num-num":
        return _numeric_matrix(X, cols_comb, sample_weight, n_jobs, method)

    if (assoc_fn is weighted_theils_u and kind == "nom-nom") or (
        assoc_fn is correlation_ratio and kind == "nom-num"
    ):
        return _categorical_matrix(X, cols_comb, sample_weight, n_jobs, kind)

    # Setup parallel computation
    _assoc_fn = partial(_compute_matrix_entries, func_xyw=assoc_fn)
    return parallel_matrix_entries(
        func=_assoc_fn,
        df=X,
        comb_list=cols_comb,
        sample_weight=sample_weight,
        n_jobs=n_jobs,
    )


################################
# Association predictor-target
################################


def f_oneway_weighted(*args):
    """
    Calculate the weighted F-statistic for one-way ANOVA (continuous target, categorical predictor).

    Parameters
    ----------
    X : array-like of shape (n_samples,)
        The predictor dataframe.
    y : array-like of shape (n_samples,)
        The target vector.
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None.

    Returns
    -------
    float
        The value of the F-statistic.

    Notes
    -----
    Weights are frequency mass, not normalized proportions. N is the retained
    total weight and must exceed K, the number of positive-mass groups. Integer
    weights agree with literal row replication; fractional mass only defines
    a score. One group is rejected. Constant observations return NaN; distinct
    constant group levels return infinity. Both outputs have shape (1,).

    The F-statistic is calculated as:

    .. math::
        F = \\frac{SS_B / (K-1)}{SS_W / (N-K)}

    SS_B sums group mass times squared group-mean deviations from the global
    mean. SS_W sums frequency-weighted squared deviations from each group mean.
    """
    args = _check_weighted_groups(args)
    n_classes = len(args)
    if n_classes < 2:
        raise ValueError("ANOVA requires at least two positive-mass groups.")
    # compute the total weight per level
    weight_per_class = np.array([a[1].sum() for a in args])
    # total weight
    tot_weight = np.sum(weight_per_class)
    if tot_weight <= n_classes:
        raise ValueError("Frequency weight total must exceed the number of ANOVA groups.")
    ssbn, sswn = _weighted_group_sums(args)
    dfbn = n_classes - 1
    dfwn = tot_weight - n_classes
    msb = ssbn / float(dfbn)
    msw = sswn / float(dfwn)
    if msw == 0.0 and msb == 0.0:
        warnings.warn("Features [0] are constant.", UserWarning)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = msb / msw
    # flatten matrix to vector in sparse case
    f = np.asarray(f).ravel()
    return f


def f_cat_regression(x, y, sample_weight=None, as_frame=False):
    """f_cat_regression computes the weighted ANOVA F-value for the provided sample.
    (continuous target, categorical predictor)

    Parameters
    ----------
    x : pd.Series of shape (n_samples,)
        The predictor vector, the first categorical predictor
    y : pd.Series of shape (n_samples,)
        second categorical predictor, order doesn't matter, symmetrical association
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    as_frame: bool
        return output as a dataframe or a float

    Returns
    -------
    float
        value of the F-statistic
    """
    x, y, sample_weight = _check_association_pair(x, y, sample_weight)

    # one 2-uple per level of the categorical feature x
    args = [
        (
            y[safe_mask(y, x == k)],
            sample_weight[safe_mask(sample_weight, x == k)],
        )
        for k in pd.unique(x)
    ]

    if as_frame:
        x_name = x.name if isinstance(x, pd.Series) else "var"
        y_name = y.name if isinstance(y, pd.Series) else "target"
        return pd.DataFrame(
            {"row": x_name, "col": y_name, "val": f_oneway_weighted(*args)[0]},
            index=[0],
        )
    else:
        return f_oneway_weighted(*args)[0]


def f_cat_regression_parallel(X, y, sample_weight=None, n_jobs=1, handle_na="drop"):
    """f_cat_regression_parallel computes the weighted ANOVA F-value for the provided categorical predictors
    using parallelization of the code (continuous target, categorical predictor).

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    y : array-like of shape (n_samples,)
        The target vector
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        the number of cores to use for the computation, by default 1
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.Series
        the value of the F-statistic for each predictor

    Notes
    -----
    Uses the frequency-weighted ANOVA contract of f_oneway_weighted. Predictors
    constant on retained positive-weight rows score zero in this relevance
    wrapper; the direct ANOVA API still rejects fewer than two usable groups.
    A predictor with at least as many positive-mass levels as the retained
    weight total has no within-group degrees of freedom and scores NaN.
    """

    # Cramer's V only for categorical columns
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    cat_cols = dtypes_dic["cat"]

    X, y, sample_weight = _check_relevance_input(X, y, sample_weight, handle_na)
    target = y.name

    X = X.drop(columns=[target])

    # parallelize jobs
    _f_stat_cat = partial(_compute_series, func_xyw=f_cat_regression)
    levels = X.loc[sample_weight > 0, cat_cols].nunique()
    mass = sample_weight.sum()
    varying_cols = [c for c in cat_cols if 1 < levels[c] < mass]
    constants = pd.Series(0.0, index=[c for c in cat_cols if levels[c] <= 1])
    undefined = pd.Series(np.nan, index=[c for c in cat_cols if 1 < levels[c] >= mass])
    result = parallel_df(
        func=_f_stat_cat,
        df=X[varying_cols],
        series=y,
        sample_weight=sample_weight,
        n_jobs=n_jobs,
    )
    return pd.concat([result, constants, undefined]).sort_values(
        ascending=False, kind="stable"
    )


def f_cont_regression_parallel(
    X, y, sample_weight=None, n_jobs=-1, force_finite=True, handle_na="drop"
):
    """Univariate linear regression tests returning F-statistic.

    Compute each predictor's weighted Pearson correlation with the response,
    then convert its squared correlation to an F ranking score. Positive and
    negative associations of equal magnitude receive the same score.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The predictor dataframe.
    y : array-like of shape (n_samples,)
        The target vector.
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None.
    n_jobs : int, optional
        The number of cores to use for the computation, by default -1.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.
    force_finite : bool, optional
        Replace undefined scores with zero and infinite scores with the
        maximum finite float. No p-values are returned.

    Returns
    -------
    f_statistic : array-like of shape (n_features,)
        F-statistic for each feature.

    Notes
    -----
    Uses Pearson correlation and retained frequency mass N, with N - 2 degrees
    of freedom; N <= 2 is rejected. Integer weights reproduce row replication.
    Weights are never normalized. Fractional mass defines a score only.
    """
    X, y, sample_weight = _check_relevance_input(X, y, sample_weight, handle_na)
    target = y.name

    deg_of_freedom = sample_weight.sum() - 2
    if deg_of_freedom <= 0:
        raise ValueError("Frequency weight total must exceed 2 for regression relevance.")
    correlation_coefficient = wcorr_series(
        X, target, sample_weight, n_jobs, handle_na, method="pearson"
    )
    constant = X.loc[sample_weight > 0].nunique() <= 1
    constant_cols = constant[constant].index.intersection(correlation_coefficient.index)
    correlation_coefficient.loc[constant_cols] = np.nan
    if constant[target]:
        correlation_coefficient[:] = np.nan

    corr_coef_squared = (correlation_coefficient**2).clip(upper=1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        f_statistic = corr_coef_squared / (1 - corr_coef_squared) * deg_of_freedom

    if force_finite and not np.isfinite(f_statistic).all():
        # case where there is a perfect (anti-)correlation
        # f-statistics can be set to the maximum and p-values to zero
        mask_inf = np.isinf(f_statistic)
        f_statistic[mask_inf] = np.finfo(f_statistic.dtype).max
        # case where the target or some features are constant
        # f-statistics would be minimum and thus p-values large
        mask_nan = np.isnan(f_statistic)
        f_statistic[mask_nan] = 0.0

    return f_statistic.drop(labels=[target]).sort_values(ascending=False)


def f_stat_regression_parallel(
    X, y, sample_weight=None, n_jobs=-1, force_finite=True, handle_na="drop"
):
    """Bounded mixed regression relevance for ranking.

    Applies F / (1 + F) to both numeric and categorical F-style scores, without
    centering or rescaling by the other predictors. Returns a labelled Series
    on [0, 1]: zero means no relevance and perfect dependence maps to one.
    This shared bounded scale is a ranking heuristic, not a common effect size
    or calibrated mixed-type significance. Large F values may round to one.

    X is a predictor DataFrame; y and sample_weight are positional array-like
    vectors. Weights retain the frequency-mass contract of the underlying
    relevance functions, including their degrees-of-freedom checks. n_jobs
    controls workers; handle_na is 'drop', 'fill', or None.

    With force_finite=True (default), undefined constant scores map to zero.
    With False, undefined scores remain NaN; infinity maps to one in either
    case. The primitive f_cont_* and f_cat_* APIs still return raw scores.
    Underlying validation is preserved, including one-class ANOVA rejection.
    """
    f_stat_cont_series = f_cont_regression_parallel(
        X,
        y,
        sample_weight,
        n_jobs,
        force_finite=force_finite,
        handle_na=handle_na,
    )
    f_stat_cat_series = f_cat_regression_parallel(
        X, y, sample_weight, n_jobs, handle_na=handle_na
    )

    scores = pd.concat([f_stat_cont_series, f_stat_cat_series]).replace(
        np.inf, np.finfo(float).max
    )
    if force_finite:
        scores = scores.fillna(0.0)
    relevance = scores / (1 + scores)
    return relevance.sort_values(ascending=False, kind="stable")


def f_cont_classification(x, y, sample_weight=None, as_frame=False):
    """f_cont_classification computes the weighted ANOVA F-value for the provided sample.
    Categorical target, continuous predictor.

    Parameters
    ----------
    x : pd.Series of shape (n_samples,)
        The predictor vector, the first categorical predictor
    y : pd.Series of shape (n_samples,)
        second categorical predictor, order doesn't matter, symmetrical association
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    as_frame: bool
        return output as a dataframe or a float

    Returns
    -------
    float :
        value of the F-statistic
    """
    x, y, sample_weight = _check_association_pair(x, y, sample_weight)

    # one 2-uple per level of the categorical target y, continuous predictor x
    args = [
        (
            x[safe_mask(x, y == k)],
            sample_weight[safe_mask(sample_weight, y == k)],
        )
        for k in pd.unique(y)
    ]

    if as_frame:
        x_name = x.name if isinstance(x, pd.Series) else "var"
        y_name = y.name if isinstance(y, pd.Series) else "target"
        return pd.DataFrame(
            {"row": x_name, "col": y_name, "val": f_oneway_weighted(*args)[0]},
            index=[0],
        )
    else:
        return f_oneway_weighted(*args)[0]


def f_cont_classification_parallel(
    X, y, sample_weight=None, n_jobs=-1, handle_na="drop"
):
    """f_cont_classification_parallel computes the weighted ANOVA F-value
    for the provided categorical predictors using parallelization of the code.
    Categorical target, continuous predictor.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The set of regressors that will be tested sequentially
    y : array-like of shape (n_samples,)
        The target vector
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    n_jobs : int, optional
        the number of cores to use for the computation, by default -1
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    pd.Series
        the value of the F-statistic for each predictor
    """
    dtypes_dic = create_dtype_dict(X, dic_keys="dtypes")

    num_cols = dtypes_dic["num"]

    X, y, sample_weight = _check_relevance_input(X, y, sample_weight, handle_na)
    target = y.name
    X = X.drop(target, axis=1)

    # parallelize jobs
    _f_stat_cont_clf = partial(_compute_series, func_xyw=f_cont_classification)
    return parallel_df(
        func=_f_stat_cont_clf,
        df=X[num_cols],
        series=y,
        sample_weight=sample_weight,
        n_jobs=n_jobs,
    )


def f_cat_classification_parallel(
    X,
    y,
    sample_weight=None,
    n_jobs=-1,
    force_finite=True,
    handle_na="drop",
):
    """
    F statistic of each nominal predictor's association with the classes.

    The statistic is the F approximation of Pillai's trace for the dummy-coded
    predictor against the dummy-coded classes, a MANOVA test computed from the
    Pearson chi-square of the weighted contingency table. With two predictor
    levels it equals the one-way ANOVA F (``f_classif``) of the predictor's
    dummy across classes, and with two classes the ANOVA F of the class
    indicator across levels. Under independence it is near 1 whatever the
    number of levels, like the numeric ANOVA F, so both rank on one scale.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The predictor dataframe.
    y : array-like of shape (n_samples,)
        The target vector.
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None.
    n_jobs : int, optional
        Validated for compatibility; the tables are computed in-process.
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.
    force_finite : bool, optional
        Replace undefined scores with zero and infinite scores with the
        maximum finite float. No p-values are returned.

    Returns
    -------
    f_statistic : pd.Series
        Pillai-trace F for each nominal predictor.

    Notes
    -----
    With L predictor levels, K classes and N retained frequency mass, Pillai's
    trace is V = chi2 / N, s = min(L, K) - 1 and
    F = (N - L - K + 1 + s) / max(L - 1, K - 1) * V / (s - V),
    with (L - 1)(K - 1) numerator degrees of freedom. N must exceed 2. Integer
    weights reproduce row replication; fractional mass defines a score only.
    Predictors constant on positive-weight retained rows, or a constant
    response, score zero. A predictor with too many levels for N
    (N - L - K + 1 + s <= 0) is undefined: NaN, or zero with force_finite.
    Perfect dependence returns infinity, or maximum float with force_finite.
    With handle_na=None, rows where a predictor is missing are left out of its
    own table.

    References
    ----------
    Pillai, K. C. S. (1955). Some new test criteria in multivariate analysis.
    The Annals of Mathematical Statistics, 26(1), 117-121.
    """
    X, y, sample_weight = _check_relevance_input(X, y, sample_weight, handle_na)
    target = y.name
    X = X.drop(columns=[target])
    if sample_weight.sum() <= 2:
        raise ValueError("Frequency weight total must exceed 2 for categorical relevance.")
    columns = create_dtype_dict(X, dic_keys="dtypes")["cat"]
    _effective_n_jobs(n_jobs, len(columns))
    positive = sample_weight > 0
    classes = pd.factorize(y)[0]
    values = []
    for label in columns:
        codes = _observed_codes(X[label])
        keep = positive & (codes >= 0)
        values.append(
            _pillai_f(*_chi_square(codes[keep], classes[keep], sample_weight[keep]))
        )
    f_statistic = pd.Series(values, index=pd.Index(columns), dtype=float)
    if force_finite:
        f_statistic = f_statistic.replace(np.inf, np.finfo(float).max).fillna(0.0)
    return f_statistic.sort_values(ascending=False, kind="stable")


def f_stat_classification_parallel(
    X, y, sample_weight=None, n_jobs=1, force_finite=True, handle_na="drop"
):
    """Bounded mixed classification relevance for ranking.

    Applies F / (1 + F) to both numeric and categorical F-style scores, without
    centering or rescaling by the other predictors. Returns a labelled Series
    on [0, 1]: zero means no relevance and perfect dependence maps to one.
    This shared bounded scale is a ranking heuristic, not a common effect size
    or calibrated mixed-type significance. Large F values may round to one.

    X is a predictor DataFrame; y and sample_weight are positional array-like
    vectors. Weights retain the frequency-mass contract of the underlying
    relevance functions, including their degrees-of-freedom checks. n_jobs
    controls workers; handle_na is 'drop', 'fill', or None.

    With force_finite=True (default), undefined constant scores map to zero.
    With False, undefined scores remain NaN; infinity maps to one in either
    case. The primitive f_cont_* and f_cat_* APIs still return raw scores.
    Underlying validation is preserved, including one-class ANOVA rejection.
    """
    f_stat_cont_series = f_cont_classification_parallel(
        X, y, sample_weight, n_jobs, handle_na=handle_na
    )
    f_stat_cat_series = f_cat_classification_parallel(
        X,
        y,
        sample_weight,
        n_jobs,
        handle_na=handle_na,
        force_finite=force_finite,
    )

    scores = pd.concat([f_stat_cont_series, f_stat_cat_series]).replace(
        np.inf, np.finfo(float).max
    )
    if force_finite:
        scores = scores.fillna(0.0)
    relevance = scores / (1 + scores)
    return relevance.sort_values(ascending=False, kind="stable")


#######################################################
# MRMR statistics on pairwise-complete rows (FCQ scale)
#######################################################

# MRMR treats an aggregate redundancy within this distance of 1 as perfect.
_PERFECT = 1e-12

# MRMR statistics need this many residual degrees of freedom, in weight mass and
# in positive-weight rows. With fewer, chance F values are heavy-tailed (infinite
# variance below 5), so a nearly unique nominal or a column observed on a few
# rows could outrank real signal, and a pair on a few shared rows can be perfectly
# associated by chance.
_MIN_RESIDUAL_DF = 10

# _pairwise_pearson recomputes a pair on its own rows when the vector's sum of
# squares about the pair mean falls below this fraction of its sum about the
# overall mean. The one-pass correction then cancels, with an error in |r| of
# about 2e-15 divided by the fraction, and an affine duplicate must stay within
# _PERFECT of 1.
_CANCELLATION = 1e-2


def _enough_df(mass, count, levels):
    """Whether a fit with ``levels`` parameters leaves enough residual df.

    Both the weight mass and the ``count`` of positive-weight rows must leave
    them, as heavy weights on a few rows add no independent information.
    ``levels`` is 2 for a correlation, the number of groups for an ANOVA and
    the larger number of levels for a contingency table. The tolerance absorbs
    rounding in sums of fractional weights.
    """
    return np.minimum(mass, count) - np.maximum(levels, 2) >= _MIN_RESIDUAL_DF - 1e-9


def _observed_codes(series):
    """Integer codes of a nominal column; -1 marks a missing value."""
    return np.asarray(pd.factorize(series)[0], dtype=np.int64)


def _numeric_values(X, columns):
    """Float values of numeric columns; NaN marks a missing value."""
    values = X[columns].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Numeric predictors must be finite or missing.")
    return values


def _pairwise_pearson(X, columns, vector, weights):
    """Weighted Pearson correlation of each numeric column with ``vector``.

    Each pair uses the positive-weight rows where both values are observed and
    is centered on its own weighted means; all columns share one pass of
    matrix-vector products. Returns the correlations, and the weight mass and
    number of each pair's rows. A pair with a constant variable or no rows has
    correlation NaN; exact duplicates and opposites have exactly 1 and -1.
    """
    rows = ~np.isnan(vector) & (weights > 0)
    values = _numeric_values(X, columns)[rows]
    vector, weights = vector[rows], weights[rows]
    observed = ~np.isnan(values)
    missing = ~observed
    mass = np.einsum("i,ij->j", weights, observed)
    count = observed.sum(axis=0)
    if not len(vector):
        return np.full(len(columns), np.nan), mass, count
    has_rows = mass > 0
    # Rows outside a pair can overflow the shared moments; such pairs are
    # recomputed on their own rows below.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Center each column on its pair mean, after an observed origin.
        origin = values[0].copy()
        late = np.isnan(origin)
        if late.any():
            origin[late] = values[observed[:, late].argmax(axis=0), np.flatnonzero(late)]
        values -= origin
        np.copyto(values, 0.0, where=missing)
        values -= np.divide(weights @ values, mass, out=np.zeros_like(mass), where=has_rows)
        np.copyto(values, 0.0, where=missing)
        # Center the vector once; each pair then corrects for its own mean.
        target = vector - vector[0]
        target -= np.average(target, weights=weights)
        weighted = weights * target
        target_mean = np.divide(
            np.einsum("i,ij->j", weighted, observed),
            mass,
            out=np.zeros_like(mass),
            where=has_rows,
        )
        raw_square = np.einsum("i,ij->j", weighted * target, observed)
        target_square = raw_square - mass * target_mean**2
        squares = np.einsum("i,ij,ij->j", weights, values, values)
        products = weighted @ values - target_mean * (weights @ values)
    # That correction cancels when a pair's rows sit far from the vector's mean
    # for their spread, down to rounding noise when the vector is constant on
    # them: center those pairs on their own rows after an observed origin. Rows
    # outside a pair can also overflow the shared moments.
    local = (target_square <= _CANCELLATION * raw_square) | ~np.isfinite(
        target_square
    ) | ~np.isfinite(products)
    for j in np.flatnonzero(has_rows & local):
        pair = observed[:, j]
        part = vector[pair] - vector[pair][0]
        part -= np.average(part, weights=weights[pair])
        target_square[j] = weights[pair] @ part**2
        products[j] = (weights[pair] * part) @ values[pair, j]
    defined = (squares > 0) & (target_square > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.clip(products / (np.sqrt(squares) * np.sqrt(target_square)), -1.0, 1.0)
    r[~defined] = np.nan
    # Rounding must not weaken the full penalty of exact duplicates and opposites.
    for j in np.flatnonzero(defined & (np.abs(r) > 1 - 1e-6)):
        raw = _numeric_values(X, [columns[j]])[rows, 0]
        pair = observed[:, j]
        if np.array_equal(raw[pair], vector[pair]):
            r[j] = 1.0
        elif np.array_equal(raw[pair], -vector[pair]):
            r[j] = -1.0
    return r, mass, count


def _correlation_f(r, mass):
    """F of a one-predictor linear regression from its correlation and mass."""
    r2 = np.minimum(np.square(r), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = r2 / (1.0 - r2) * (mass - 2.0)
    # A constant variable explains nothing; too little mass leaves F undefined.
    return np.where(mass > 2.0, np.where(np.isnan(r), 0.0, f), np.nan)


def _anova_parts(values, codes, weights):
    """Weighted one-way ANOVA sums of ``values`` across the groups in ``codes``.

    Rows must be observed with positive weight. Returns the weight mass, the
    number of groups and the between- and within-group sums of squares.
    """
    if not len(values):
        return 0.0, 0, 0.0, 0.0
    group_mass = np.bincount(codes, weights=weights)
    values = values - values[0]
    group_sum = np.bincount(codes, weights=weights * values)
    groups = group_mass > 0
    means = np.divide(group_sum, group_mass, out=np.zeros_like(group_sum), where=groups)
    mass = group_mass.sum()
    between = np.dot(group_mass, (means - group_sum.sum() / mass) ** 2)
    within = np.dot(weights, (values - means[codes]) ** 2)
    return mass, int(groups.sum()), between, within


def _anova_f(mass, groups, between, within):
    """One-way ANOVA F; NaN without within-group degrees of freedom."""
    if mass <= max(groups, 2):
        return np.nan
    if groups < 2 or between == 0:
        return 0.0
    if within == 0:
        return np.inf
    return between / (groups - 1) / (within / (mass - groups))


def _eta(mass, groups, between, within):
    """Correlation ratio; NaN when its ANOVA F is undefined or a variable is constant."""
    total = between + within
    if mass <= max(groups, 2) or groups < 2 or total == 0:
        return np.nan
    return float(np.sqrt(between / total))


def _chi_square(left, right, weights):
    """Pearson chi-square of the weighted table of two nominal code arrays.

    Rows must be observed with positive weight. Only nonzero cells are formed,
    so memory does not grow with the product of the level counts. Returns the
    statistic, the weight mass and the two numbers of levels.
    """
    if not len(left):
        return 0.0, 0.0, 0, 0
    left_mass = np.bincount(left, weights=weights)
    right_mass = np.bincount(right, weights=weights)
    width = len(right_mass)
    keys, inverse = np.unique(left * width + right, return_inverse=True)
    cells = np.bincount(inverse.ravel(), weights=weights)
    ratio = (cells / left_mass[keys // width]) * (cells / right_mass[keys % width])
    mass = weights.sum()
    rows, cols = int((left_mass > 0).sum()), int((right_mass > 0).sum())
    if len(keys) == max(rows, cols):
        # Each level of the larger variable falls in one level of the other: the
        # association is perfect, which rounding must not weaken.
        return mass * (min(rows, cols) - 1), mass, rows, cols
    chi2 = mass * max(ratio.sum() - 1.0, 0.0)
    return chi2, mass, rows, cols


def _pillai_f(chi2, mass, rows, cols):
    """F approximation of Pillai's trace for two dummy-coded nominal variables.

    The trace chi2 / mass is the sum of squared canonical correlations. With two
    levels on either side, the F equals the one-way ANOVA F of that binary
    variable. Constant variables score zero; NaN means too little mass.
    """
    if rows < 2 or cols < 2:
        return 0.0 if mass > 2 else np.nan
    s = min(rows, cols) - 1
    df2 = mass - rows - cols + 1 + s
    if df2 <= 0:
        return np.nan
    if chi2 >= s * mass:
        return np.inf
    trace = chi2 / mass
    return df2 / (max(rows, cols) - 1) * trace / (s - trace)


def _cramer_v_value(chi2, mass, rows, cols):
    """Uncorrected Cramér's V; NaN when its Pillai F is undefined."""
    if rows < 2 or cols < 2 or mass - rows - cols + min(rows, cols) <= 0:
        return np.nan
    return float(np.sqrt(min(chi2 / (mass * (min(rows, cols) - 1)), 1.0)))


def _numeric_response(y):
    try:
        return y.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Regression relevance requires a numeric response.") from error


def _frequency_weights(sample_weight, n_samples):
    weights = validate_sample_weight(sample_weight, n_samples)
    return np.ones(n_samples) if weights is None else np.asarray(weights, dtype=float)


def _mrmr_relevance(X, y, sample_weight=None, task="regression", n_jobs=1):
    """Raw F relevance of each predictor, the numerator of the FCQ criterion.

    Each predictor is scored on the positive-weight rows where it is observed
    (pairwise deletion). Regression uses the F of a one-predictor linear
    regression for numeric predictors (``f_regression``) and the one-way ANOVA
    F of the response across levels for nominal ones. Classification uses the
    one-way ANOVA F across classes for numeric predictors (``f_classif``) and
    the Pillai-trace F of the contingency table for nominal ones (see
    ``f_cat_classification_parallel``). A two-level nominal predictor scores the
    F of its dummy, as in the dummy-encoded FCQ of Zhao et al. (2019).

    Weights are frequency counts: their total on a predictor's rows sets its
    F's residual degrees of freedom, so rescaling weights changes scores. A
    predictor is unavailable (NaN) when its rows leave fewer than 10 residual
    degrees of freedom (2, its number of groups or its larger number of table
    levels, subtracted from both the weight mass and the number of rows): such
    F values are too heavy-tailed to rank. A predictor or response that is
    constant on those rows scores zero.
    Infinite F, from perfect separation, maps to the largest float. Columns that
    are neither numeric nor nominal are unavailable. ``n_jobs`` is validated;
    the statistics run in-process.
    """
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'.")
    y = validate_target(y, len(X))
    weights = _frequency_weights(sample_weight, len(X))
    dtypes = create_dtype_dict(X, dic_keys="dtypes")
    numeric, nominal = dtypes["num"], dtypes["cat"]
    _effective_n_jobs(n_jobs, len(numeric) + len(nominal))
    positive = weights > 0
    scores = pd.Series(np.nan, index=X.columns, dtype=float)
    if task == "regression":
        response = _numeric_response(y)
        if weights.sum() <= 2:
            raise ValueError("Frequency weight total must exceed 2 for regression relevance.")
        r, mass, count = _pairwise_pearson(X, numeric, response, weights)
        scores.loc[numeric] = np.where(
            _enough_df(mass, count, 2), _correlation_f(r, mass), np.nan
        )
        for label in nominal:
            codes = _observed_codes(X[label])
            keep = positive & (codes >= 0)
            parts = _anova_parts(response[keep], codes[keep], weights[keep])
            enough = _enough_df(parts[0], keep.sum(), parts[1])
            scores.loc[label] = _anova_f(*parts) if enough else np.nan
    else:
        classes = _observed_codes(y)
        n_classes = np.unique(classes[positive]).size
        if n_classes < 2:
            raise ValueError("ANOVA requires at least two positive-mass groups.")
        values = _numeric_values(X, numeric)
        for j, label in enumerate(numeric):
            keep = positive & ~np.isnan(values[:, j])
            parts = _anova_parts(values[keep, j], classes[keep], weights[keep])
            enough = _enough_df(parts[0], keep.sum(), parts[1])
            scores.loc[label] = _anova_f(*parts) if enough else np.nan
        for label in nominal:
            codes = _observed_codes(X[label])
            keep = positive & (codes >= 0)
            chi2, mass, rows, cols = _chi_square(codes[keep], classes[keep], weights[keep])
            scores.loc[label] = (
                _pillai_f(chi2, mass, rows, cols)
                if _enough_df(mass, keep.sum(), max(rows, cols))
                else np.nan
            )
    return scores.replace(np.inf, np.finfo(float).max)


def _mrmr_redundancy(X, target, features, sample_weight=None, n_jobs=1):
    """Absolute association of each feature with ``target`` on a correlation scale.

    Uses ``|Pearson r|`` between numeric columns, the correlation ratio between a
    nominal and a numeric column, and uncorrected Cramér's V between nominal
    columns. All are symmetric, lie in [0, 1], and equal ``|Pearson r|`` of the
    dummy when a nominal column has two levels. Each pair uses the
    positive-weight rows where both are observed. As for relevance, a pair is
    NaN when those rows leave the matching F fewer than 10 residual degrees of
    freedom, in weight mass or in rows: a few shared rows can be perfectly
    associated by chance. It is also NaN when a variable is constant on them.
    ``n_jobs`` is validated; the statistics run in-process.
    """
    features = list(features)
    weights = _frequency_weights(sample_weight, len(X))
    _effective_n_jobs(n_jobs, len(features))
    kinds = create_dtype_dict(X, dic_keys="col_names")
    positive = weights > 0
    result = pd.Series(np.nan, index=pd.Index(features), dtype=float)
    numeric = [c for c in features if kinds[c] == "num"]
    nominal = [c for c in features if kinds[c] == "cat"]
    if kinds[target] == "num":
        vector = _numeric_values(X, [target])[:, 0]
        r, mass, count = _pairwise_pearson(X, numeric, vector, weights)
        result.loc[numeric] = np.where(
            _enough_df(mass, count, 2), np.abs(r), np.nan
        )
        for label in nominal:
            codes = _observed_codes(X[label])
            keep = positive & (codes >= 0) & ~np.isnan(vector)
            parts = _anova_parts(vector[keep], codes[keep], weights[keep])
            enough = _enough_df(parts[0], keep.sum(), parts[1])
            result.loc[label] = _eta(*parts) if enough else np.nan
    elif kinds[target] == "cat":
        codes = _observed_codes(X[target])
        values = _numeric_values(X, numeric)
        for j, label in enumerate(numeric):
            keep = positive & (codes >= 0) & ~np.isnan(values[:, j])
            parts = _anova_parts(values[keep, j], codes[keep], weights[keep])
            enough = _enough_df(parts[0], keep.sum(), parts[1])
            result.loc[label] = _eta(*parts) if enough else np.nan
        for label in nominal:
            other = _observed_codes(X[label])
            keep = positive & (codes >= 0) & (other >= 0)
            chi2, mass, rows, cols = _chi_square(other[keep], codes[keep], weights[keep])
            result.loc[label] = (
                _cramer_v_value(chi2, mass, rows, cols)
                if _enough_df(mass, keep.sum(), max(rows, cols))
                else np.nan
            )
    return result


############
# Utilities
############


def _check_relevance_input(X, y, sample_weight, handle_na):
    """Apply one row policy without overwriting a predictor with the response."""
    y = validate_target(y, len(X))
    target = y.name if y.name is not None else "target"
    while target in X.columns:
        target = f"{target}_"
    X = X.copy()
    X[target] = y.array
    X, sample_weight = _check_association_input(X, sample_weight, handle_na)
    return X, X[target].copy(), sample_weight


def _weighted_group_sums(args):
    """Center before squaring, and accumulate within-group residuals directly."""
    origin = args[0][0][0]
    centered = [(v - origin, w) for v, w in args]
    masses = np.array([w.sum() for _, w in centered])
    means = np.array([np.average(v, weights=w) for v, w in centered])
    mean = np.average(means, weights=masses)
    between = np.sum(masses * (means - mean) ** 2)
    within = sum(np.sum(w * (v - m) ** 2) for (v, w), m in zip(centered, means))
    return between, within


def _check_association_pair(x, y, sample_weight):
    """Direct statistics require complete inputs; zero-weight rows add no groups."""
    x = validate_target(x, np.size(x))
    y = validate_target(y, len(x))
    weights = validate_sample_weight(sample_weight, len(x))
    if weights is None:
        weights = np.ones(len(x))
    return x, y, weights


def _check_weighted_groups(args):
    """Validate every group, then omit groups without positive weight mass."""
    groups = []
    for values, weights in args:
        values = np.asarray(values, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if values.ndim != 1 or weights.ndim != 1 or len(values) != len(weights):
            raise ValueError(
                "Each group must contain aligned one-dimensional observations and weights."
            )
        if not np.isfinite(values).all():
            raise ValueError("Group observations must be finite.")
        groups.append((values, weights))
    validate_sample_weight(np.concatenate([w for _, w in groups]) if groups else [])
    return [(v[w > 0], w[w > 0]) for v, w in groups if (w > 0).any()]


def _check_association_input(X, sample_weight=None, handle_na="drop"):
    """_check_association_input private function. Check the inputs,
    convert X to a pd.DataFrame if needed, adds column names if non are provided.
    Check if the sample_weight is None or of the right dimensionality and handle NA
    according to the chosen methods (drop, fill, None).

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        predictor dataframe
    sample_weight : array-like of shape (n_samples,), optional
        The weight vector, by default None
    handle_na : str, optional
        "drop" deletes rows listwise; "fill" uses zero for numeric values and a
        distinct missing category for nominal values; None leaves rows unchanged.
        Default is "drop". Caller data is not modified.

    Returns
    -------
    tuple
        the dataframe and the sample weights

    Raises
    ------
    ValueError
        if sample_weight contains NA
    """

    if handle_na is not None and (
        not isinstance(handle_na, str) or handle_na not in ("drop", "fill")
    ):
        raise ValueError("handle_na must be 'drop', 'fill', or None.")

    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=[f"pred_{i}" for i in range(X.shape[1])])
    if not X.columns.is_unique:
        raise ValueError("X must have unique column labels.")

    sample_weight = validate_sample_weight(sample_weight, len(X))
    if sample_weight is None:
        sample_weight = np.ones(len(X))

    # handle nans
    if handle_na is None:
        pass
    elif handle_na == "drop":
        # mask the na
        na_mask = (~X.isnull().any(axis=1)).values
        X, sample_weight = X.loc[na_mask, :], sample_weight[na_mask]
    else:
        X = X.copy()
        for col, series in X.items():
            if not series.isna().any():
                continue
            if _is_categorical_dtype(series.dtype):
                series = series.astype("category")
                missing = "__arfs_missing__"
                while missing in series.cat.categories:
                    missing += "_"
                X[col] = series.cat.add_categories([missing]).fillna(missing)
            else:
                X[col] = series.fillna(0)
    if len(X) == 0:
        raise ValueError("No observations remain after the missing-value policy.")
    sample_weight = validate_sample_weight(sample_weight, len(X))
    return X, sample_weight


def is_list_of_str(str_list):
    """Raise an exception if ``str_list`` is not a list of strings
    Parameters
    ----------
    str_list : list
        to list to be tested

    Raises
    ------
    TypeError
        if ``str_list`` is not a ``list[str]``
    """
    if str_list is not None:
        return isinstance(str_list, list) and all(isinstance(s, str) for s in str_list)


def matrix_to_xy(df, columns=None, reset_index=False):
    """matrix_to_xy wide to long format of the association matrix

    Parameters
    ----------
    df : pd.DataFrame
        the wide format of the association matrix
    columns : list of str, optional
        list of column names, by default None
    reset_index : bool, optional
        wether to reset_index or not, by default False

    Returns
    -------
    pd.DataFrame
        the long format of the association matrix
    """
    bool_index = np.tril(np.ones(df.shape), 0).astype(bool)
    xy = df.where(bool_index).stack().dropna()
    if reset_index:
        xy = xy.reset_index()
        xy.columns = columns or ["row", "col", "val"]
    return xy


def xy_to_matrix(xy):
    """xy_to_matrix long to wide format of the association matrix

    Parameters
    ----------
    xy : pd.DataFrame
        the long format of the association matrix, 3 columns.

    Returns
    -------
    pd.DataFrame

    """
    xy = xy.pivot(index="row", columns="col").fillna(0)
    xy.columns = xy.columns.droplevel(0)
    return xy.rename_axis(None, axis=1).rename_axis(None, axis=0)


###############
# visualization
###############


def cluster_sq_matrix(sq_matrix, method="ward"):
    """
    Apply agglomerative clustering to sort a square correlation matrix.

    Parameters
    ----------
    sq_matrix : pd.DataFrame
        A nonempty square correlation matrix. A singleton is returned as a copy
        without clustering, preserving its value even when undefined.
    method : str, optional
        The linkage method, by default "ward".

    Returns
    -------
    pd.DataFrame
        A sorted square matrix.

    Example
    -------
    >>> from some_module import association_matrix, cluster_sq_matrix

    >>> assoc = association_matrix(iris_df, plot=False)
    >>> assoc_clustered = cluster_sq_matrix(assoc, method="complete")
    """
    if sq_matrix.shape[0] == 0 or sq_matrix.shape[0] != sq_matrix.shape[1]:
        raise ValueError("sq_matrix must be a nonempty square matrix.")
    if len(sq_matrix) == 1:
        return sq_matrix.copy()
    d = pdist(sq_matrix.values)
    L = sch.linkage(d, method=method)
    ind = sch.fcluster(L, 0.5 * d.max(), "distance")
    columns = [sq_matrix.columns.tolist()[i] for i in list(np.argsort(ind))]
    sq_matrix = sq_matrix.reindex(columns, axis=1)
    sq_matrix = sq_matrix.reindex(columns, axis=0)
    return sq_matrix


def heatmap(
    data, row_labels, col_labels, ax=None, cbar_kw=None, cbarlabel="", **kwargs
):
    """heatmap Create a heatmap from a numpy array and two lists of labels.

    Parameters
    ----------
    data : array-like of shape (M, N)
        matrix to plot
    row_labels : array-like of shape (M,)
        labels for the rows
    col_labels : array-like of shape (N,)
        labels for the columns
    ax : matplotlib.axes.Axes, optional
        A `matplotlib.axes.Axes` instance to which the heatmap is plotted.  If
        not provided, use current axes or create a new one, by default None
    cbar_kw : dict, optional
         A dictionary with arguments to `matplotlib.Figure.colorbar`, by default None
    cbarlabel : str, optional
        The label for the colorbar, by default ""
    kwargs : dict, optional
        All other arguments are forwarded to `imshow`.

    Returns
    -------
    tuple
        imgshow and cbar objects
    """
    from matplotlib import pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    if ax is None:
        ax = plt.gca()

    if cbar_kw is None:
        cbar_kw = {}

    # Plot the heatmap
    im = ax.imshow(data, **kwargs)

    # Create colorbar
    divider = make_axes_locatable(ax)

    ax_cb = divider.append_axes("right", size="5%", pad=0.05)
    fig = ax.get_figure()
    fig.add_axes(ax_cb)

    cbar = ax.figure.colorbar(im, cax=ax_cb, **cbar_kw)
    cbar.ax.set_ylabel(cbarlabel, rotation=-90, va="bottom")

    # Show all ticks and label them with the respective list entries.
    ax.set_xticks(np.arange(data.shape[1]), labels=col_labels)
    ax.set_yticks(np.arange(data.shape[0]), labels=row_labels)

    # Let the horizontal axes labeling appear on top.
    ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor")

    # Turn spines off and create white grid.
    ax.spines[:].set_visible(False)

    ax.set_xticks(np.arange(data.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="w", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    return im, cbar


def annotate_heatmap(
    im,
    data=None,
    valfmt="{x:.2f}",
    textcolors=("black", "white"),
    threshold=None,
    **textkw,
):
    """annotate_heatmap annotates a heatmap

    Parameters
    ----------
    im : matplotlib.axes.Axes
        The AxesImage to be labeled
    data : array-like of shape (M, N), optional
        data to illustrate, if none is provided the function retrieves
        the array of the mlp obkect, by default None
    valfmt : str, optional
        annotation formating, by default "{x:.2f}"
    textcolors : tuple, optional
        A pair of colors.  The first is used for values below a threshold,
        the second for those above, by default ("black", "white")
    threshold : float, optional
        Value in data units according to which the colors from textcolors are
        applied.  If None (the default) uses the middle of the colormap as
        separation, by default None
    textkw : dict, optional
        All other arguments are forwarded to mpl annotation.

    Returns
    -------
    _type_
        _description_
    """

    if not isinstance(data, (list, np.ndarray)):
        data = im.get_array()

    # Normalize the threshold to the images color range.
    if threshold is not None:
        threshold = im.norm(threshold)
    else:
        threshold = im.norm(data.max()) / 2.0

    # Set default alignment to center, but allow it to be
    # overwritten by textkw.
    kw = {"horizontalalignment": "center", "verticalalignment": "center"}
    kw.update(textkw)

    # Get the formatter in case a string is supplied
    if isinstance(valfmt, str):
        from matplotlib.ticker import StrMethodFormatter

        valfmt = StrMethodFormatter(valfmt)

    # Loop over the data and create a `Text` for each "pixel".
    # Change the text's color depending on the data.
    texts = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            kw.update(color=textcolors[int(im.norm(data[i, j]) > threshold)])
            text = im.axes.text(j, i, valfmt(data[i, j], None), **kw)
            texts.append(text)

    return texts


def plot_association_matrix(
    assoc_mat,
    suffix_dic=None,
    ax=None,
    cmap="PuOr",
    cbarlabel=None,
    figsize=None,
    show=True,
    cbar_kw=None,
    imgshow_kw=None,
    annotate=False,
):
    """plot_association_matrix renders the sorted associations/correlation matrix.
    The sorting is done using hierarchical clustering,
    very like in seaborn or other packages.
    Categorical(nom): uncertainty coefficient & correlation ratio from 0 to 1.
    The uncertainty coefficient is asymmetrical, (approximating how much the elements on the
    left PROVIDE INFORMATION on elements in the row). Continuous(con): symmetrical numerical
    correlations (Spearman's) from -1 to 1

    Parameters
    ----------
    assoc_mat : pd.DataFrame
        the square association frame
    suffix_dic : Dict[str, str], optional
        dictionary of data type for adding suffixes to column names
        in the plotting utility for association matrix, by default None
    ax : matplotlib.axes.Axes, optional
        _description_, by default None
    cmap : str, optional
        the colormap. Please use a scientific colormap. See the ``scicomap`` package, by default "PuOr"
    cbarlabel : str, optional
        the colorbar label, by default None
    figsize : Tuple[float, float], optional
        figure size in inches, by default None
    show : bool, optional
        Whether or not to display the figure, by default True
    cbar_kw : Dict, optional
        colorbar kwargs, by default None
    imgshow_kw : Dict, optional
        imgshow kwargs, by default None
    annotate : bool
        Whether to annotate or not the colormap

    Returns
    -------
    matplotlib.figure and matplotlib.axes.Axes
        the figure and the axes
    """
    from matplotlib import pyplot as plt

    assoc_mat = cluster_sq_matrix(assoc_mat)

    # default size if None
    if figsize is None:
        ncol = len(assoc_mat)
        figsize = (ncol / 2.5, ncol / 2.5)

    # provide default to the figure
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # provide default to imshow
    if imgshow_kw is None:
        imgshow_kw = {"vmin": -1, "vmax": 1}

    # provide default to the colorbar
    if cbar_kw is None:
        cbar_kw = {"ticks": [-1, -0.5, 0, 0.5, 1]}

    # rename the columns for keeping track of num vs cat columns
    if suffix_dic is not None:
        rename_dic = {c: f"{c}_{suffix_dic[c]}" for c in assoc_mat.columns}
        assoc_mat = assoc_mat.rename(columns=rename_dic)
        assoc_mat = assoc_mat.rename(index=rename_dic)

    im, _cbar = heatmap(
        assoc_mat.values,
        assoc_mat.columns,
        assoc_mat.columns,
        ax=ax,
        cmap=cmap,
        cbarlabel=cbarlabel,
        cbar_kw=cbar_kw,
        **imgshow_kw,
    )

    if annotate:
        annotate_heatmap(im, valfmt="{x:.1f}", textcolors=("white", "black"))

    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_association_matrix_int(
    assoc_mat, suffix_dic=None, cmap="PuOr", figsize=(800, 600), cluster_matrix=True
):
    """Plot the interactive sorted associations/correlation matrix.
    The sorting is done using hierarchical clustering,
    very like in seaborn or other packages.
    Categorical(nom): uncertainty coefficient & correlation ratio from 0 to 1.
    The uncertainty coefficient is assymmetrical, (approximating how much the elements on the
    left PROVIDE INFORMATION on elements in the row). Continuous(con): symmetrical numerical
    correlations (Spearman's) from -1 to 1

    Parameters
    ----------
    assoc_mat : pd.DataFrame
        the square association frame
    suffix_dic : Dict[str, str], optional
        dictionary of data type for adding suffixes to column names
        in the plotting utility for association matrix, by default None
    cmap : str, optional
        the colormap. Please use a scientific colormap. See the ``scicomap`` package, by default "PuOr"
    figsize : Tuple[float, float], optional
        figure size in inches, by default None
    cluster_matrix : bool
        whether or not to cluster the square matrix, by default True

    Returns
    -------
    panel.Column
        the panel object
    """
    try:
        import holoviews as hv
    except ImportError:
        raise ImportError(
            "Holoviews is not installed. Please install it using 'pip install holoviews'."
        )

    try:
        import panel as pn
    except ImportError:
        raise ImportError(
            "Panel is not installed. Please install it using 'pip install panel'."
        )

    cmap = cmap if cmap is not None else "coolwarm"

    # rename the columns for keeping track of num vs cat columns
    if suffix_dic is not None:
        rename_dic = {c: f"{c}_{suffix_dic[c]}" for c in assoc_mat.columns}
        assoc_mat = assoc_mat.rename(columns=rename_dic)
        assoc_mat = assoc_mat.rename(index=rename_dic)

    if cluster_matrix:
        assoc_mat = cluster_sq_matrix(assoc_mat)

    heatmap = hv.HeatMap((assoc_mat.columns, assoc_mat.index, assoc_mat)).redim.range(
        z=(-1, 1)
    )

    heatmap.opts(
        tools=["tap", "hover"],
        height=figsize[1],
        width=figsize[0],
        toolbar="left",
        colorbar=True,
        cmap=cmap,
        fontsize={"title": 12, "ticks": 12, "minor_ticks": 12},
        xrotation=90,
        invert_xaxis=False,
        invert_yaxis=True,
        xlabel="",
        ylabel="",
    )
    title_str = "**Continuous (con) and Categorical (nom) Associations **"
    sub_title_str = (
        "*Categorical(nom): uncertainty coefficient & correlation ratio from 0 to 1. The uncertainty "
        "coefficient is asymmetrical, (approximating how much the elements on the "
        "left PROVIDE INFORMATION on elements in the row). Continuous(con): symmetrical numerical "
        "correlations (Spearman's) from -1 to 1*"
    )
    panel_layout = pn.Column(
        pn.pane.Markdown(title_str, align="start", style={"color": "#575757"}),  # bold
        pn.pane.Markdown(
            sub_title_str, align="start", style={"color": "#575757"}
        ),  # italic
        heatmap,
        background="#ebebeb",
    )

    gc.enable()
    del assoc_mat
    gc.collect()
    return panel_layout
