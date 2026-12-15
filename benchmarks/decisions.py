"""Decision statistics for the registered M02 benchmark panels."""

from collections import defaultdict

import numpy as np
from designs import CLUSTERED_SCENARIOS, SCENARIOS, TEMPORAL_SCENARIOS

SELECTORS = ("Leshy", "GrootCV")
MATCHED_PANELS = ("96", "192")
PANELS = (*MATCHED_PANELS, "defaults")
FAMILIES = {
    "ordinary regression": [
        (s, "regression")
        for s in SCENARIOS
        if s not in {"weighted", "poisson", "clustered", "temporal"}
    ],
    "ordinary classification": [
        (s, "classification")
        for s in SCENARIOS
        if s not in {"weighted", "poisson", "clustered", "temporal"}
    ],
    "weighted": [
        ("weighted", "regression"),
        ("weighted", "classification"),
        ("poisson", "poisson"),
    ],
    "clustered": [
        (s, task)
        for s in sorted(CLUSTERED_SCENARIOS)
        for task in ("regression", "classification")
    ],
    "temporal": [
        (s, task)
        for s in sorted(TEMPORAL_SCENARIOS)
        for task in ("regression", "classification")
    ],
}
R1_COHORTS = sorted(
    (s, task) for cells in FAMILIES.values() for s, task in cells if s in SCENARIOS
)
R2_LIMITS = {"false_selections": 0.25, "recall": 0.05, "held_out_loss": 0.01}


def interval(values):
    values = np.asarray(values, dtype=float)
    means = (
        np.random.default_rng(42).choice(values, size=(2_000, len(values))).mean(axis=1)
    )
    return float(values.mean()), *map(float, np.quantile(means, [0.025, 0.975]))


def collect(rows):
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["panel"], row["scenario"], row["task"], row["method"]].append(row)
    return cohorts


def paired_rows(cohorts, seeds, cells, left, right, target=None):
    """Require exactly one successful fit per expected seed before pairing."""
    missing, paired = [], []
    for scenario, task in cells:
        by_method = []
        for panel, method in (left, right):
            key = panel, scenario, task, method
            rows = cohorts.get(key, ())
            budget_ok = target is None or all(
                abs(row.get("trees_fitted", 0) - target) <= target / 21 for row in rows
            )
            if (
                not budget_ok
                or len(rows) != len(seeds)
                or {r["seed"] for r in rows} != set(seeds)
                or any(row["status"] != "ok" for row in rows)
            ):
                missing.append(key)
            else:
                by_method.append(sorted(rows, key=lambda row: row["seed"]))
        if len(by_method) == 2:
            paired.append(list(zip(*by_method, strict=True)))
    return paired, sorted(set(missing))


def paired_interval(pairs, metric):
    """Average differences within seed before bootstrapping across seeds."""
    differences = []
    for cell in pairs:
        if metric in {"recall", "singleton_recall"} and all(
            a.get(metric) is None and b.get(metric) is None for a, b in cell
        ):
            continue
        row = []
        for left, right in cell:
            a, b = left.get(metric), right.get(metric)
            if a is None or b is None:
                return None
            delta = a - b
            if metric == "held_out_loss":
                scale = left.get("all_features_loss")
                if (
                    scale is None
                    or scale <= 0
                    or scale != right.get("all_features_loss")
                ):
                    return None
                delta /= scale
            row.append(delta)
        differences.append(row)
    return interval(np.mean(differences, axis=0)) if differences else None


def recommendation(cohorts, seeds, panel):
    left, right = SELECTORS
    target = int(panel) if panel in MATCHED_PANELS else None
    pairs, missing = paired_rows(
        cohorts, seeds, R1_COHORTS, (panel, left), (panel, right), target
    )
    if missing:
        return {"status": "unmatched", "unmatched": missing}
    recall = paired_interval(pairs, "recall")
    if recall is None:
        return {"status": "recall unavailable"}
    _, low, high = recall
    qualifying = [
        mode for mode, bound in zip(SELECTORS, (low, -high)) if bound >= -0.05
    ]
    metrics = {"recall": recall}
    if len(qualifying) == 1:
        return {"status": "decisive", "winner": qualifying[0], "intervals": metrics}
    if not qualifying:
        return {"status": "neither mode met the recall margin", "intervals": metrics}

    for metric in (
        "false_selections",
        "recall",
        "held_out_loss",
        "serial_wall_seconds",
    ):
        result = paired_interval(pairs, metric)
        if result is None:
            status = (
                "serial runtime required"
                if metric == "serial_wall_seconds"
                else f"{metric} unavailable"
            )
            return {"status": status, "intervals": metrics}
        metrics[metric] = result
        _, low, high = result
        if low > 0 or high < 0:
            left_wins = low > 0 if metric == "recall" else high < 0
            return {
                "status": "decisive",
                "winner": left if left_wins else right,
                "intervals": metrics,
            }
    return {"status": "intervals overlap zero", "intervals": metrics}


def degradation(pairs, metric):
    result = paired_interval(pairs, metric)
    if result is None or metric != "recall":
        return result
    mean, low, high = result
    return -mean, -high, -low


def retirement(cohorts, seeds, winner):
    if winner is None:
        return {"eligible": False, "reason": "R1 inconclusive"}

    margins = []
    blockers = []
    for panel in MATCHED_PANELS:
        for family, cells in FAMILIES.items():
            pairs, missing = paired_rows(
                cohorts,
                seeds,
                cells,
                (panel, winner),
                (panel, "BoostAGroota"),
                int(panel),
            )
            if missing:
                blockers.extend(f"Unmatched {' / '.join(key)}" for key in missing)
                continue
            for metric, limit in R2_LIMITS.items():
                result = degradation(pairs, metric)
                accepted = result is not None and result[2] <= limit
                margins.append((panel, family, metric, result, limit, accepted))
                if not accepted:
                    blockers.append(
                        f"{panel} / {family} / {metric} did not meet its degradation margin"
                    )
        for scenario, task in (cell for family in FAMILIES.values() for cell in family):
            modes = [
                paired_rows(
                    cohorts,
                    seeds,
                    [(scenario, task)],
                    (panel, mode),
                    (panel, "BoostAGroota"),
                    int(panel),
                )
                for mode in SELECTORS
            ]
            missing = {key for _, unmatched in modes for key in unmatched}
            if missing:
                blockers.extend(f"Unmatched {' / '.join(key)}" for key in missing)
                continue
            for metric in R2_LIMITS:
                results = [degradation(pairs, metric) for pairs, _ in modes]
                if all(result is not None and result[1] > 0 for result in results):
                    blockers.append(
                        f"{panel} / {scenario} / {task} / {metric} favored BoostAGroota over both modes"
                    )
    return {
        "eligible": not blockers,
        "margins": margins,
        "blockers": sorted(set(blockers)),
    }


def group_power(cohorts, seeds):
    outcomes = {}
    for method in SELECTORS:
        pairs, missing = paired_rows(
            cohorts,
            seeds,
            [
                ("group_singletons", "regression"),
                ("group_singletons", "classification"),
            ],
            ("groups", method),
            ("group_features", method),
            192,
        )
        result = None if missing else paired_interval(pairs, "singleton_recall")
        outcomes[method] = {
            "interval": result,
            "passes": result is not None and result[1] >= -0.05,
            "unmatched": missing,
        }
    return outcomes


def evaluate(rows, seeds):
    cohorts = collect(rows)
    panels = {panel: recommendation(cohorts, seeds, panel) for panel in PANELS}
    agreed = {result.get("winner") for result in panels.values()}
    winner = agreed.pop() if len(agreed) == 1 else None
    return {
        "recommendation": winner or "GrootCV",
        "decisive": winner is not None,
        "panels": panels,
        "retire_boostagroota": retirement(cohorts, seeds, winner),
        "group_power": group_power(cohorts, seeds),
    }
