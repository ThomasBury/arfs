"""Synthetic feature-selection designs with known relevant features."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit

SCENARIOS = (
    "null",
    "signal",
    "weak",
    "correlated",
    "high_cardinality_noise",
    "mixed",
    "interaction",
    "weighted",
    "poisson",
    "clustered",
    "temporal",
    "rare",
)
STRESS_SCENARIOS = ("clustered_noise", "temporal_noise")
GROUP_SCENARIOS = ("group_correlated", "group_null", "group_singletons", "group_mixed")
CLUSTERED_SCENARIOS = {"clustered", "clustered_noise"}
TEMPORAL_SCENARIOS = {"temporal", "temporal_noise"}
DEPENDENT_SCENARIOS = CLUSTERED_SCENARIOS | TEMPORAL_SCENARIOS


class Design(NamedTuple):
    X: pd.DataFrame
    y: pd.Series
    weights: np.ndarray | None
    groups: np.ndarray | None
    relevant: tuple[frozenset[str], ...]


def data(task, scenario, seed, rows):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(rows, 12)), columns=[f"x{i}" for i in range(12)])
    signal = 3 * X.x0 + 2 * X.x1
    relevant = ({"x0"}, {"x1"})
    weights = groups = None
    noise = rng.normal(size=rows)
    if scenario in {"null", "group_null"}:
        signal = np.zeros(rows)
        relevant = ()
    elif scenario == "weak":
        signal = 0.6 * X.x0 + 0.45 * X.x1
    elif scenario in {"correlated", "group_correlated"}:
        X["x2"] = X.x0 + 0.1 * rng.normal(size=rows)
        relevant = ({"x0", "x2"}, {"x1"})
    elif scenario == "high_cardinality_noise":
        X["x11"] = pd.Categorical(rng.permutation(rows).astype(str))
    elif scenario == "mixed":
        X["x1"] = pd.Categorical(np.where(X.x1 > 0, "high", "low"))
        X["x11"] = pd.Categorical(rng.integers(0, 20, rows).astype(str))
        signal = 3 * X.x0 + 3 * (X.x1 == "high") - 1.5
    elif scenario == "interaction":
        signal = 3 * X.x0 * X.x1
    elif scenario == "weighted":
        weights = np.where(X.x0 > 0, 4.0, 1.0)
    elif scenario == "poisson":
        weights = rng.uniform(0.5, 3.0, rows)
        rate = np.exp(0.6 * X.x0 + 0.4 * X.x1)
        y = pd.Series(rng.poisson(rate * weights) / weights)
        return Design(X, y, weights, groups, tuple(map(frozenset, relevant)))
    elif scenario in CLUSTERED_SCENARIOS:
        groups = np.arange(rows) // 10
        effects = rng.normal(scale=0.5, size=groups[-1] + 1)
        noise += effects[groups]
        if task == "classification":
            signal += effects[groups]
        if scenario == "clustered_noise":
            X["x11"] = rng.normal(size=len(effects))[groups]
    elif scenario in TEMPORAL_SCENARIOS:
        for t in range(1, rows):
            noise[t] += 0.8 * noise[t - 1]
        if task == "classification":
            signal += 0.4 * noise
        if scenario == "temporal_noise":
            dependent = rng.normal(size=rows)
            for t in range(1, rows):
                dependent[t] += 0.8 * dependent[t - 1]
            X["x11"] = dependent
    elif scenario == "rare":
        # Allocate signal rows in both chronological partitions before splitting.
        X["x0"] = 0.0
        cut = rows * 3 // 4
        for start, stop in ((0, cut), (cut, rows)):
            active = rng.choice(
                np.arange(start, stop), size=(stop - start) // 100, replace=False
            )
            X.loc[active, "x0"] = 1.0
        signal = (12.0 if task == "regression" else 8.0) * X.x0
        if task == "classification":
            signal -= 1.0
        relevant = ({"x0"},)

    if task == "classification":
        probability = 1 / (1 + np.exp(-np.asarray(signal)))
        y = rng.binomial(1, probability)
    else:
        y = signal + noise
    return Design(X, pd.Series(y), weights, groups, tuple(map(frozenset, relevant)))


def split(task, scenario, seed, design):
    X, y, _, groups, _ = design
    if scenario in DEPENDENT_SCENARIOS:
        cv = TimeSeriesSplit(n_splits=3) if groups is None else GroupKFold(n_splits=4)
        train, test = list(cv.split(X, y, groups))[-1]
    else:
        cut = len(X) * 3 // 4
        train, test = np.arange(cut), np.arange(cut, len(X))
    if scenario in TEMPORAL_SCENARIOS:
        cv = TimeSeriesSplit(n_splits=3)
    elif scenario in CLUSTERED_SCENARIOS:
        cv = GroupKFold(n_splits=3)
    elif task == "classification":
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    else:
        cv = KFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(
        cv.split(
            X.iloc[train], y.iloc[train], None if groups is None else groups[train]
        )
    )
    return train, test, folds


def fixed_groups(scenario, columns):
    """Declare benchmark groups independently of the ground-truth blocks."""
    if scenario == "group_correlated":
        groups = {"substitutes": ("x0", "x2")}
    elif scenario in {"group_null", "group_singletons"}:
        groups = {"noise_block": tuple(columns[4:])}
    else:
        groups = {"mixed_block": ("x0", "x2", "x3"), "noise_block": ("x4", "x5")}

    assigned = {column for members in groups.values() for column in members}
    groups.update((column, (column,)) for column in columns if column not in assigned)
    return dict(sorted(groups.items(), key=lambda item: columns.get_loc(item[1][0])))


def group_metrics(selected, declared, relevant):
    selected = set(selected)
    truth = set().union(*relevant)
    selected_groups = sum(selected.issuperset(members) for members in declared.values())
    false_groups = sum(
        selected.issuperset(members) and truth.isdisjoint(members)
        for members in declared.values()
    )
    signal_singletons = {
        members[0]
        for members in declared.values()
        if len(members) == 1 and members[0] in truth
    }
    return {
        "selected_groups": selected_groups,
        "false_groups": false_groups,
        "singleton_recall": len(selected & signal_singletons) / len(signal_singletons)
        if signal_singletons
        else None,
    }


def selection_metrics(selected, relevant):
    selected = set(selected)
    true_features = set().union(*relevant)
    return {
        "recall": len(selected & true_features) / len(true_features)
        if true_features
        else None,
        "group_recall": sum(bool(selected & group) for group in relevant)
        / len(relevant)
        if relevant
        else None,
        "false_selections": len(selected - true_features),
    }
