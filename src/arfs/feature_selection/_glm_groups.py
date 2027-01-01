"""Whole variables of a GLM design, shared by the group lasso and stepwise search.

A variable is a group of design columns. Each group is replaced by an
orthonormal basis of its columns, so two codings of a categorical variable that
span the same columns give the same selection.
"""

from dataclasses import dataclass
from numbers import Real
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

from ._shadow import resolve_groups

# Relative size below which a direction of the design counts as redundant.
_RANK_TOL = 1e-9


def _is_text(column):
    if column.dtype == object:
        return any(isinstance(value, str) for value in column)
    return pd.api.types.is_string_dtype(column.dtype)


def text_as_categories(X):
    """Give text columns a categorical type that lists all their levels.

    Row subsets, such as cross-validation folds, then keep the complete list.
    """
    text = [i for i in range(X.shape[1]) if _is_text(X.iloc[:, i])]
    if not text:
        return X  # The same object: a copy would lose the metadata of Patsy.
    out = X.copy()
    for i in text:
        out.isetitem(i, out.iloc[:, i].astype("category"))
    return out


def category_levels(X):
    """Map the position of each categorical column of ``X`` to its levels."""
    dtypes = enumerate(X.dtypes)
    return {
        i: dtype.categories
        for i, dtype in dtypes
        if isinstance(dtype, pd.CategoricalDtype)
    }


def check_level_counts(X):
    """Raise if a categorical column looks like an identifier."""
    for i in category_levels(X):
        count = X.iloc[:, i].nunique()
        if 2 * count > len(X):
            raise ValueError(
                f"Column {X.columns[i]!r} has {count} levels for {len(X)} rows. Drop "
                "it, or group its rare levels first."
            )


def encode(X, levels):
    """Replace the categorical columns of ``X`` by one 0/1 column per level.

    Returns the numeric frame, and the input position of each of its columns.
    ``levels`` comes from the training data; other levels are an error.
    """
    if not levels:
        booleans = [i for i, d in enumerate(X.dtypes) if pd.api.types.is_bool_dtype(d)]
        if booleans:
            # Older pandas versions mix booleans and numbers into an object array.
            X = X.copy()
            for i in booleans:
                X.isetitem(i, X.iloc[:, i].astype(float))
        return X, np.arange(X.shape[1])
    blocks, labels, origin = [], [], []
    taken = set(X.columns)
    for i, label in enumerate(X.columns):
        column = X.iloc[:, i]
        if i not in levels:
            blocks.append(column.to_numpy(dtype=float)[:, None])
            labels.append(label)
            origin.append(i)
            continue
        if column.isna().any():
            raise ValueError(
                f"Column {label!r} has missing values. Give them a level of their own."
            )
        # As objects: an interval index would also match the numbers it contains.
        values = pd.Index(column, dtype=object)
        codes = pd.Index(levels[i], dtype=object).get_indexer(values)
        if (codes < 0).any():
            unknown = values[codes < 0][0]
            raise ValueError(
                f"Column {label!r} has the level {unknown!r}, absent from the fitted "
                "data. Declare every level in a pandas categorical column."
            )
        blocks.append((codes[:, None] == np.arange(len(levels[i]))).astype(float))
        for level in levels[i]:
            name = f"{label}[{level}]"
            while name in taken:
                name += "_"
            taken.add(name)
            labels.append(name)
            origin.append(i)
    columns = pd.Index(labels, dtype=object, tupleize_cols=False)
    return pd.DataFrame(np.hstack(blocks), X.index, columns), np.array(origin)


def encode_training(X):
    """Encode ``X`` with its own levels. Returns also these levels.

    A variable with a single level in the data carries no information. Its column
    becomes zero, so that it is not mistaken for a supplied intercept.
    """
    levels = category_levels(X)
    encoded, origin = encode(X, levels)
    single = [i for i in levels if X.iloc[:, i].nunique() == 1]
    if single:
        encoded.loc[:, np.isin(origin, single)] = 0.0
    return encoded, origin, levels


def infer_groups(X):
    """Return one group of columns per Patsy term of ``X``."""
    remedy = (
        "Place the selector directly after PatsyTransformer, pass a mapping from "
        "variable names to columns, or pass the original table with groups=None."
    )
    info = getattr(X, "design_info", None)
    if info is None:
        raise ValueError(
            f"groups='infer' needs the metadata of a Patsy design. {remedy}"
        )
    if list(info.column_names) != list(X.columns):
        # An in-place column change leaves the metadata of the original design.
        raise ValueError(
            f"The Patsy metadata does not match the columns of X. {remedy}"
        )
    groups = {}
    for term in info.terms:
        if len(term.factors) > 1:
            raise ValueError(
                f"groups='infer' does not support the interaction {term.name()!r}: "
                "it could be kept without its main effects. Pass a mapping to "
                "choose its group."
            )
        if term.factors:
            groups[term.name()] = list(X.columns[info.term_slices[term]])
    return groups


def resolve_variables(X, columns, groups):
    """Return the variables of ``X`` as a mapping from name to column positions.

    ``columns`` holds the exact labels of ``X``. ``groups=None`` makes every
    column its own variable.
    """
    if isinstance(groups, str):
        if groups != "infer":
            raise ValueError("groups must be None, 'infer' or a mapping.")
        groups = infer_groups(X)
    return resolve_groups(columns, {} if groups is None else groups)


def check_level(level):
    """Raise unless ``level`` is a probability strictly between 0 and 1."""
    if isinstance(level, bool) or not isinstance(level, Real) or not 0 < level < 1:
        raise ValueError("level must be a number strictly between 0 and 1.")


def _basis(values, weights, intercept):
    """Orthonormal basis Q of the columns, with Q'WQ / sum(w) = I.

    With an intercept the columns are centered first. Redundant directions are
    dropped, so the number of columns of Q is the rank of the group.
    """
    n = len(values)
    share = np.full(n, 1 / n) if weights is None else weights / weights.sum()
    if intercept:
        # A constant column can leave rounding noise after centering.
        varying = np.ptp(values, axis=0) > 0
        values = np.where(varying, values - share @ values, 0.0)
    scale = np.sqrt(share @ values**2)
    values = values[:, scale > 0] / scale[scale > 0]
    if not values.shape[1]:
        return np.empty((n, 0))
    root = np.sqrt(share)[:, None]
    _, size, axes = np.linalg.svd(root * values, full_matrices=False)
    keep = size > _RANK_TOL * size[0]
    return values @ (axes[keep].T / size[keep])


def independent_columns(values):
    """Mask of the columns that are not linear combinations of earlier ones."""
    basis = np.zeros_like(values)
    mask = np.zeros(values.shape[1], dtype=bool)
    for index, column in enumerate(values.T):
        size = np.linalg.norm(column)
        if size == 0:
            continue
        rest = column / size
        for _ in range(2):  # The second pass removes rounding errors.
            rest = rest - basis[:, mask] @ (basis[:, mask].T @ rest)
        left = np.linalg.norm(rest)
        if left > _RANK_TOL:
            basis[:, index] = rest / left
            mask[index] = True
    return mask


def leaves_range(family):
    """Whether statsmodels can end at means that the family rejects.

    It does for Gamma without a log link, and for inverse links: it starts at an
    infinite mean, and no step is checked. The deviance is infinite at the edge of
    the valid range, so the best fit is inside. This does not hold for the other
    links that can leave the range, such as the identity link of Poisson.
    """
    links = sm.families.links
    if isinstance(family, sm.families.Gamma):
        return not isinstance(family.link, links.Log)
    return isinstance(family.link, (links.InversePower, links.InverseSquared))


def valid_mean(family, mean):
    """Whether the family accepts all these means."""
    if not np.isfinite(mean).all():
        return False
    if isinstance(family, sm.families.Gaussian):
        return True
    if isinstance(family, sm.families.Binomial):
        return bool((mean >= 0).all() and (mean <= 1).all())
    return bool((mean > 0).all())


def _label_key(label):
    return type(label).__qualname__, repr(label)


def _solve(matrix, vector, scale=None):
    """Pseudo-inverse of a positive semidefinite matrix times a vector.

    ``scale`` is the size against which a direction counts as zero.
    """
    values, axes = np.linalg.eigh(matrix)
    keep = values > 1e-12 * (values[-1] if scale is None else scale)
    axes = axes[:, keep]
    return axes @ ((axes.T @ vector) / values[keep])


def _scoring_step(exog, information, gradient):
    """Fisher scoring step, without the directions that the data cannot estimate."""
    values, axes = np.linalg.eigh(exog.T @ (information[:, None] * exog))
    if values[0] <= 1e-8 * values[-1]:
        # The cross-product squares the condition number and hides small directions.
        triangle = np.linalg.qr(np.sqrt(information)[:, None] * exog, mode="r")
        _, size, rows = np.linalg.svd(triangle)
        values = np.zeros(exog.shape[1])
        values[: len(size)] = size**2
        axes = rows.T
    keep = values > _RANK_TOL**2 * values.max()
    axes = axes[:, keep]
    return axes @ ((axes.T @ gradient) / values[keep])


@dataclass
class Refit:
    """An unpenalized fit: unit-scale deviance and basis coefficients."""

    deviance: float
    coef: np.ndarray


@dataclass
class GroupedDesign:
    """A GLM response with the orthonormal bases of its candidate variables.

    Variables are held in an order that depends on their column labels only.
    Every computation, tie-breaking included, is therefore the same whatever the
    column order of the input.
    """

    y: np.ndarray
    weights: Optional[np.ndarray]
    family: object
    intercept: bool
    names: list
    members: list  # positions of the input columns of each variable
    encoded: list  # positions of their columns in the numeric design
    blocks: list  # slice of ``matrix`` that holds the basis of each variable
    matrix: np.ndarray  # intercept, if any, then the bases

    @classmethod
    def build(
        cls, design, offset, labels, origin, variables, y, weights, family, intercept
    ):
        """Group the columns of ``design``.

        ``offset`` is the number of generated columns before the encoded columns,
        ``labels`` the input labels, ``origin`` the input position of each encoded
        column, and ``intercept`` the
        position of the intercept in ``design`` or None.
        """
        values = design.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("X must contain finite numbers only.")
        entries = []
        for name, members in variables.items():
            encoded = np.flatnonzero(np.isin(origin, members))
            if intercept is not None and intercept - offset in encoded:
                if len(encoded) > 1:
                    raise ValueError(
                        f"Group {name!r} contains the intercept column. Leave it "
                        "out of the groups."
                    )
                continue
            # By input label, then by level: generated names could collide.
            ordered = sorted(encoded, key=lambda i: (_label_key(labels[origin[i]]), i))
            basis = _basis(
                values[:, [offset + position for position in ordered]],
                weights,
                intercept is not None,
            )
            key = [_label_key(labels[origin[i]]) for i in ordered]
            entries.append((key, name, tuple(members), encoded, basis))
        entries.sort(key=lambda entry: entry[0])
        first = 0 if intercept is None else 1
        ends = first + np.cumsum([0] + [entry[4].shape[1] for entry in entries])
        return cls(
            y=y,
            weights=weights,
            family=family,
            intercept=intercept is not None,
            names=[entry[1] for entry in entries],
            members=[entry[2] for entry in entries],
            encoded=[entry[3] for entry in entries],
            blocks=[slice(a, b) for a, b in zip(ends[:-1], ends[1:], strict=True)],
            matrix=np.hstack(
                [np.ones((len(y), first)), *(entry[4] for entry in entries)]
            ),
        )

    @property
    def ranks(self):
        return np.array([block.stop - block.start for block in self.blocks], dtype=int)

    @property
    def candidates(self):
        """Indices of the variables that vary, the only ones that can enter."""
        return [index for index, rank in enumerate(self.ranks) if rank]

    def columns(self, chosen, intercept=True):
        """Positions in ``matrix`` of some variables, after the intercept."""
        first = [np.arange(int(self.intercept and intercept))]
        return np.concatenate(
            first
            + [np.arange(self.blocks[i].start, self.blocks[i].stop) for i in chosen]
        ).astype(int)

    def input_columns(self, chosen):
        """Sorted input positions of the columns of some variables."""
        return sorted(position for i in chosen for position in self.members[i])

    def encoded_columns(self, chosen):
        """Sorted positions of the columns of some variables in the design."""
        return sorted(position for i in chosen for position in self.encoded[i])

    def input_order(self, chosen):
        """Sort variables by the position of their first column in the input."""
        return sorted(chosen, key=lambda index: self.members[index][0])

    def group_columns(self, labels):
        """Map each variable name to its column labels, in input order."""
        order = self.input_order(range(len(self.names)))
        return {self.names[i]: tuple(labels[j] for j in self.members[i]) for i in order}

    def deviance(self, eta):
        """Unit-scale deviance, or infinity if the family rejects the means."""
        with np.errstate(all="ignore"):
            mean = self.family.link.inverse(eta)
            if not valid_mean(self.family, mean):
                return np.inf
            weights = 1.0 if self.weights is None else self.weights
            value = float(self.family.deviance(self.y, mean, var_weights=weights))
        return value if np.isfinite(value) else np.inf

    def working(self, eta):
        """Score of the linear predictor and its expected information, per row."""
        with np.errstate(all="ignore"):
            mean = self.family.link.inverse(eta)
            slope = self.family.link.deriv(mean)
            variance = self.family.variance(mean)
            weights = 1.0 if self.weights is None else self.weights
            score = weights * (self.y - mean) / (variance * slope)
            information = weights / (variance * slope**2)
        score[~np.isfinite(score)] = 0.0
        information[~np.isfinite(information)] = 0.0
        return score, information

    def refit(self, chosen, max_iter=100):
        """Unpenalized fit of some variables, or None if it did not converge.

        Fisher scoring that halves any step which lowers the deviance too little or
        leaves the range of the family. If a level has no events, its coefficient has no
        finite estimate; the deviance then converges to its limit.
        """
        columns = self.columns(chosen)
        exog = self.matrix[:, columns]
        coef = np.zeros(len(columns))
        if self.intercept:
            coef[0] = self.null()
        eta = exog @ coef
        deviance = self.deviance(eta)
        if np.isinf(deviance) and len(columns):
            # Without an intercept, zero may be an invalid linear predictor.
            start = self.family.link(self.family.starting_mu(self.y))
            coef = np.linalg.lstsq(exog, start, rcond=None)[0]
            eta = exog @ coef
            deviance = self.deviance(eta)
        if np.isinf(deviance):
            return None
        if not len(columns):
            return Refit(deviance, coef)
        tolerance = 1e-10 * deviance  # Scales with the weights, as the deviance.
        for _ in range(max_iter):
            score, information = self.working(eta)
            gradient = exog.T @ score
            step = _scoring_step(exog, information, gradient)
            expected = gradient @ step  # The fall in deviance of a full step.
            converged = expected <= tolerance
            for halvings in range(40):
                moved = eta + exog @ step
                value = self.deviance(moved)
                # Any smaller fall would allow endless steps across the optimum.
                if value <= deviance - 0.5 * expected / 2**halvings:
                    coef, eta, deviance = coef + step, moved, value
                    break
                step = step / 2
            else:
                # Rounding can hide the last improvement, but not a larger one.
                return Refit(deviance, coef) if converged else None
            if converged:
                return Refit(deviance, coef)
        return None

    def predictor(self, chosen, fit):
        """Linear predictor of a refit of some variables."""
        return self.matrix[:, self.columns(chosen)] @ fit.coef

    def rank(self, chosen):
        """Rank of the joint design of some variables, the intercept included."""
        columns = self.columns(chosen)
        if not len(columns):
            return 0
        return int(np.linalg.matrix_rank(self.matrix[:, columns], rtol=_RANK_TOL))

    def resolve_dispersion(self, dispersion):
        """Return the one dispersion that every compared model shares.

        None means 1 for the families whose variance has no free scale and the
        Pearson estimate for the others; "pearson" always means the estimate. It
        comes from the model with every candidate variable, which must converge
        and leave at least half of the rows as residual degrees of freedom.
        """
        if isinstance(dispersion, Real) and not isinstance(dispersion, bool):
            if not (np.isfinite(dispersion) and dispersion > 0):
                raise ValueError("dispersion must be positive and finite.")
            return float(dispersion)
        if dispersion not in (None, "pearson"):
            raise ValueError("dispersion must be None, 'pearson' or a positive number.")
        known = (
            sm.families.Poisson,
            sm.families.Binomial,
            sm.families.NegativeBinomial,
        )
        if dispersion is None and isinstance(self.family, known):
            return 1.0
        rank = self.rank(self.candidates)
        fit = self.refit(self.candidates) if 2 * rank <= len(self.y) else None
        if fit is not None:
            mean = self.family.link.inverse(self.predictor(self.candidates, fit))
            weights = 1.0 if self.weights is None else self.weights
            pearson = np.sum(
                weights * (self.y - mean) ** 2 / self.family.variance(mean)
            )
            value = pearson / (len(self.y) - rank)
            empty = self.refit(())
            perfect = empty is not None and fit.deviance <= 1e-12 * empty.deviance
            if np.isfinite(value) and value > 0 and not perfect:
                return float(value)
        raise ValueError(
            "The dispersion cannot be estimated. The model with every variable "
            "must converge, not fit perfectly, and use at most half of the rows "
            "as parameters. Pass a number as dispersion, or drop variables first."
        )

    def prices(self, level):
        """Cost of each variable: the chi-square cutoff for its rank.

        The cutoff has upper-tail probability ``level`` divided by the number of
        candidates, so variables with few and many columns face the same bar.
        """
        ranks = self.ranks
        prices = np.full(len(ranks), np.nan)
        varying = ranks > 0
        prices[varying] = chi2.isf(level / max(varying.sum(), 1), ranks[varying])
        return prices

    def curvature(self, eta):
        """Score and expected information of every column at a linear predictor."""
        score, information = self.working(eta)
        weighted = self.matrix * information[:, None]
        return self.matrix.T @ score, self.matrix.T @ weighted

    def entry_statistics(self, fit, kept, additions):
        """Rao score statistic of each set of variables added to a fitted model."""
        score, information = self.curvature(self.predictor(kept, fit))
        inside = self.columns(kept)
        if len(inside):
            values, axes = np.linalg.eigh(information[np.ix_(inside, inside)])
            valid = values > 1e-12 * values[-1]
            half = (axes[:, valid] / np.sqrt(values[valid])).T @ information[inside]
            adjusted = information - half.T @ half
        else:
            adjusted = information
        out = []
        for added in additions:
            columns = self.columns(added, intercept=False)
            block = adjusted[np.ix_(columns, columns)]
            scale = information[columns, columns].max() * 1e3
            out.append(score[columns] @ _solve(block, score[columns], scale))
        return np.array(out)

    def exit_statistics(self, fit, kept):
        """Wald statistic of each variable of a fitted model.

        Too large for variables that share a direction: use it for ordering only.
        """
        exog, coef = self.matrix[:, self.columns(kept)], fit.coef
        _, information = self.working(self.predictor(kept, fit))
        covariance = np.linalg.pinv(
            exog.T @ (information[:, None] * exog), rcond=1e-12, hermitian=True
        )
        out, first = [], int(self.intercept)
        for index in kept:
            block = slice(first, first + self.ranks[index])
            out.append(coef[block] @ _solve(covariance[block, block], coef[block]))
            first = block.stop
        return np.array(out)

    def null(self):
        """Linear predictor of the model without variables."""
        if not self.intercept:
            return 0.0
        # Any link: the maximum likelihood mean is the weighted mean of y.
        return float(self.family.link(np.average(self.y, weights=self.weights)))

    def alpha_max(self):
        """Smallest group lasso penalty that keeps every variable out."""
        score, _ = self.working(np.full(len(self.y), self.null()))
        sizes = [
            np.linalg.norm(self.matrix[:, self.blocks[i]].T @ score)
            / np.sqrt(self.ranks[i])
            for i in self.candidates
        ]
        return max(sizes, default=0.0) / len(self.y)

    def group_lasso(self, alpha, l1_wt=1.0):
        """Return the variables that the group lasso keeps, and if it converged.

        A variable without penalty is always kept.
        """
        alpha = np.broadcast_to(alpha, len(self.names))
        if not alpha.any():
            return self.candidates, True
        coef, converged = self.solve_group_lasso(alpha, l1_wt)
        kept = [
            i for i in self.candidates if alpha[i] == 0 or coef[self.blocks[i]].any()
        ]
        return kept, converged

    def solve_group_lasso(self, alpha, l1_wt=1.0, max_iter=10_000):
        """Return the group lasso coefficients of ``matrix``.

        Minimizes -loglike / n + alpha * sum(sqrt(rank) * norm(coef)) at unit
        scale by accelerated proximal gradient steps with backtracking, started
        from the model without variables, or from the unpenalized fit if the
        family rejects that model. ``alpha`` can hold one value per variable.
        With ``l1_wt`` below 1, the penalty of a variable is the elastic net mix
        alpha * (l1_wt * sqrt(rank) * norm(coef) + (1 - l1_wt) * norm(coef)**2 / 2).

        The second value tells whether the optimality conditions hold within 1e-6
        times ``alpha_max``, or the mean size of the score terms without it. For a nonconvex loss they do not imply a global
        minimum.
        """
        candidates = self.candidates
        if not candidates:
            return np.full(int(self.intercept), self.null()), True
        n = len(self.y)
        first = int(self.intercept)
        stacked = self.matrix[:, first:]
        blocks = [
            slice(self.blocks[i].start - first, self.blocks[i].stop - first)
            for i in candidates
        ]
        alpha = np.broadcast_to(alpha, len(self.names))[candidates]
        cuts = alpha * l1_wt * np.sqrt(self.ranks[candidates])
        ridges = alpha * (1 - l1_wt)

        def loss(constant, coef):
            return self.deviance(constant + stacked @ coef) / (2 * n)

        def gradient(constant, coef):
            score, _ = self.working(constant + stacked @ coef)
            return (-score.sum() / n if self.intercept else 0.0), -(
                stacked.T @ score
            ) / n

        def shrink(coef, step):
            out = np.zeros_like(coef)
            for block, cut, ridge in zip(blocks, cuts, ridges, strict=True):
                norm = np.linalg.norm(coef[block])
                # Rounding must not select the group that defines alpha_max.
                if norm > step * cut * (1 + 1e-10):
                    shrunk = coef[block] * (1 - step * cut / norm)
                    out[block] = shrunk / (1 + step * ridge)
            return out

        def violation(constant, coef):
            slope, grad = gradient(constant, coef)
            worst = abs(slope)
            for block, cut, ridge in zip(blocks, cuts, ridges, strict=True):
                norm = np.linalg.norm(coef[block])
                if norm:
                    pull = (cut / norm + ridge) * coef[block]
                    gap = np.linalg.norm(grad[block] + pull)
                else:
                    gap = np.linalg.norm(grad[block]) - cut
                worst = max(worst, gap)
            return worst

        def full(constant, coef):
            return np.concatenate([[constant], coef]) if self.intercept else coef

        constant, coef = self.null(), np.zeros(stacked.shape[1])
        start = loss(constant, coef)
        if np.isfinite(start):
            tolerance = 1e-6 * (self.alpha_max() or alpha.max())
        else:
            fit = self.refit(tuple(candidates))
            if fit is None:
                raise ValueError(
                    "No valid starting point was found: the means leave the range of "
                    "the family. Fit an intercept or choose another link."
                )
            constant, coef = (fit.coef[0] if first else 0.0), fit.coef[first:]
            start = loss(constant, coef)
            # alpha_max does not exist here. Use the size of the score terms.
            eta = constant + stacked @ coef
            mean = self.family.link.inverse(eta)
            slope = np.abs(self.family.link.deriv(mean))
            tolerance = 1e-6 * np.mean(self.working(eta)[1] * slope * mean)
        ahead_constant, ahead = constant, coef
        _, information = self.working(constant + stacked @ coef)
        # The curvature of the intercept; it follows the unit of the weights.
        curvature, momentum = information.sum() / n or 1.0, 1.0
        largest = 1e30 * curvature
        converged = False
        for _ in range(max_iter):
            base = loss(ahead_constant, ahead)
            if np.isinf(base):  # The extrapolated point left the valid range.
                ahead_constant, ahead, momentum = constant, coef, 1.0
                base = loss(constant, coef)
            slope, grad = gradient(ahead_constant, ahead)
            while True:
                new_constant = ahead_constant - slope / curvature
                new = shrink(ahead - grad / curvature, 1 / curvature)
                shift, move = new_constant - ahead_constant, new - ahead
                bound = (
                    base
                    + slope * shift
                    + grad @ move
                    + curvature / 2 * (shift**2 + move @ move)
                )
                if loss(new_constant, new) <= bound + 1e-13 * start:
                    break
                curvature *= 2
                if curvature > largest:
                    return full(constant, coef), False
            step = curvature * max(abs(shift), np.abs(move).max())
            restart = -shift * (new_constant - constant) - move @ (new - coef) > 0
            following = 1.0 if restart else (1 + np.sqrt(1 + 4 * momentum**2)) / 2
            pull = 0.0 if restart else (momentum - 1) / following
            ahead_constant = new_constant + pull * (new_constant - constant)
            ahead = new + pull * (new - coef)
            constant, coef, momentum = new_constant, new, following
            if step <= tolerance and violation(constant, coef) <= tolerance:
                converged = True
                break
        return full(constant, coef), converged
