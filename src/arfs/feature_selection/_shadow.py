"""Shared operations for shadow columns and their evidence."""

from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np
import pandas as pd


def permute_groups(frame, groups, names, rng):
    """Draw one positional row permutation per group, preserving column dtypes."""
    names = iter(names)
    columns = {}
    for members in groups:
        order = rng.permutation(len(frame))
        for member in members:
            columns[next(names)] = frame.iloc[:, member].array.take(order)
    return pd.DataFrame(columns, index=frame.index)


def _label_index(columns):
    # Specialized indexes can accept partial labels, such as a point in an interval.
    return pd.Index(columns, dtype=object, tupleize_cols=False)


def _exact_label(columns, label):
    # Equal NumPy and pandas temporal scalars can have different hashes.
    if isinstance(label, np.datetime64) and isinstance(columns, pd.DatetimeIndex):
        return pd.Timestamp(label)
    if isinstance(label, np.timedelta64) and isinstance(columns, pd.TimedeltaIndex):
        return pd.Timedelta(label)
    return label


def select_columns(frame, labels):
    """Select fitted labels on the column axis, preserving their order."""
    columns = _label_index(frame.columns)
    if isinstance(frame.columns, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        labels = [_exact_label(frame.columns, label) for label in labels]
    labels = _label_index(labels)
    positions = columns.get_indexer_for(labels)
    if (positions < 0).any():
        missing = labels[~labels.isin(columns)].tolist()
        raise KeyError(f"Selected columns are missing from the input: {missing!r}")
    return frame.iloc[:, positions]


def resolve_groups(columns, groups):
    """Validate declared groups and return their members as fitted positions."""
    if groups is None:
        return None
    if not columns.is_unique or not isinstance(groups, Mapping):
        raise ValueError(
            "Group selection requires unique input columns and a group mapping."
        )

    labels = _label_index(columns)
    resolved = {}
    assigned = set()
    for name, members in groups.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Group names must be nonempty strings.")
        if isinstance(members, (pd.Index, np.ndarray)):
            is_sequence = members.ndim == 1
        else:
            is_sequence = isinstance(members, Sequence) and not isinstance(
                members, (str, bytes, bytearray)
            )
        if not is_sequence or not len(members):
            raise ValueError(
                f"Group {name!r} must contain a nonempty one-dimensional sequence "
                "of column labels."
            )
        positions = []
        for member in members:
            try:
                position = labels.get_loc(_exact_label(columns, member))
            except (KeyError, TypeError, pd.errors.InvalidIndexError) as error:
                raise ValueError(
                    f"Group member {member!r} is absent from the fitted input."
                ) from error
            if not isinstance(position, Integral) or position in assigned:
                raise ValueError(
                    f"Group member {member!r} must identify one unassigned fitted column."
                )
            assigned.add(position)
            positions.append(position)
        resolved[name] = tuple(sorted(positions))

    for position, column in enumerate(columns):
        if position not in assigned:
            if column in resolved:
                raise ValueError(
                    f"Group name {column!r} collides with an implicit singleton."
                )
            resolved[column] = (position,)
    return dict(sorted(resolved.items(), key=lambda group: group[1][0]))


def column_units(groups, n_columns):
    """Map each fitted column to its group for expanding selection and ranks."""
    units = np.empty(n_columns, dtype=int)
    for unit, members in enumerate(groups.values()):
        units[list(members)] = unit
    return units


def evidence_frame(columns, groups, **metrics):
    if groups is None:
        units = {"feature": pd.Series(_label_index(columns), dtype=object)}
    else:
        units = {
            "group": pd.Series(list(groups), dtype=object),
            "members": [tuple(columns.take(members)) for members in groups.values()],
        }
    return pd.DataFrame({**units, **metrics})


def exploratory_reasons(weights, groups, *, custom_folds=False, shadow_counts=None):
    reasons = []
    if custom_folds:
        reasons.append("GrootCV uses custom folds. Row exchangeability is unverified.")
    if weights is not None and np.ptp(weights) > 0:
        reasons.append(
            "Non-uniform observation weights can change the effect of row shuffling."
        )
    if groups is not None and len({len(members) for members in groups.values()}) > 1:
        reason = "Unequal group widths use separate shadow references."
        if shadow_counts:
            counts = ", ".join(
                f"{count} of width {width}"
                for width, count in sorted(shadow_counts.items())
            )
            reason += (
                f" Shadow groups drawn: {counts}. A reference from few shadow groups"
                " is weak against chance selection."
            )
        reasons.append(reason)
    return reasons


def by_width(groups):
    """Collect positions of groups having the same column count."""
    widths = {}
    for unit, members in enumerate(groups):
        widths.setdefault(len(members), []).append(unit)
    return widths


def draw_shadow_groups(groups):
    """List the source group of each shadow and the shadows available to each width.

    The first shadows follow the order of ``groups``. Extra copies double all groups
    of a width until it has at least five.
    """
    sources = list(range(len(groups)))
    draws = {}
    for width, units in by_width(groups).items():
        copies = list(units)
        while len(copies) < 5:
            copies *= 2
        extra = copies[len(units) :]
        draws[width] = [*units, *range(len(sources), len(sources) + len(extra))]
        sources.extend(extra)
    return [groups[unit] for unit in sources], draws


def shadow_positions(groups, offset):
    """Return the positions occupied by consecutive shadow groups."""
    positions = []
    for members in groups:
        end = offset + len(members)
        positions.append(tuple(range(offset, end)))
        offset = end
    return positions
