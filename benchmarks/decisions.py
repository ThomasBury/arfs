"""Decision statistics for the registered M02 benchmark panels."""

from collections import defaultdict

import numpy as np
from designs import CLUSTERED_SCENARIOS, SCENARIOS, TEMPORAL_SCENARIOS

SELECTORS = ("Leshy", "GrootCV")
MATCHED_PANELS = ("96", "192")
PANELS = (*MATCHED_PANELS, "defaults")
# M03-C panels and the fitted-tree target each one must match.
GROUP_PANELS = {"groups": 192, "group_defaults": None}
# Registered in DECISIONS.md for M03-C; the reference is the released 8.1.1 wheel.
GROUP_SEEDS = tuple(range(200, 220))
GROUP_ROWS = 2400
GROUP_REFERENCE = "f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a"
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
# M03-C gates: scenario, metric, and the bound of candidate minus reference to meet.
GROUP_GATES = (
    ("group_singletons", "noise_block_selected", "upper < 0"),
    ("group_singletons", "false_groups", "upper < 0"),
    ("group_singletons", "singleton_recall", "lower >= -0.05"),
    ("group_correlated", "group_recall", "lower >= -0.05"),
    ("group_singletons", "group_recall", "lower >= -0.05"),
    ("group_mixed", "group_recall", "lower >= -0.05"),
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


def matches_target(row, target):
    """Accept a tree count near the target, or a shorter fit with nothing undecided."""
    trees = row.get("trees_fitted", 0)
    return abs(trees - target) <= target / 21 or (
        trees < target and row.get("stopped_resolved", False)
    )


def paired_rows(cohorts, seeds, cells, left, right, target=None):
    """Require exactly one successful fit per expected seed before pairing."""
    missing, paired = [], []
    for scenario, task in cells:
        by_method = []
        for panel, method in (left, right):
            key = panel, scenario, task, method
            rows = cohorts.get(key, ())
            budget_ok = target is None or all(
                matches_target(row, target) for row in rows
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


def group_rows(rows, arm):
    """Label one wheel's rows and record whether each fit kept the noise block."""
    labelled = []
    for row in rows:
        # M03-C registered the tree target alone, without M04's early-stop rule.
        row = {**row, "method": arm, "stopped_resolved": False}
        if row["status"] == "ok" and "noise_block" in row["declared_groups"]:
            block = row["declared_groups"]["noise_block"]
            row["noise_block_selected"] = int(set(block) <= set(row["selected"]))
        labelled.append(row)
    return labelled


def group_pairs(cohorts, seeds, panel, scenario):
    """Pair both wheels on one design, or name the cohorts that cannot be paired."""
    pairs, missing = paired_rows(
        cohorts,
        seeds,
        [(scenario, "regression"), (scenario, "classification")],
        (panel, "candidate"),
        (panel, "reference"),
        GROUP_PANELS[panel],
    )
    # Both wheels must have fitted the same data.
    for pair in (pair for cell in pairs for pair in cell):
        left, right = pair
        if any(
            left[key] != right[key]
            for key in ("rows", "train_rows", "declared_groups", "all_features_loss")
        ):
            missing.append((panel, scenario, left["task"], "mismatched data"))
    return ([], sorted(set(missing))) if missing else (pairs, [])


def evaluate_groups(candidate, reference, seeds):
    """Apply the registered M03-C gates to candidate minus reference."""
    cohorts = collect(
        [*group_rows(candidate, "candidate"), *group_rows(reference, "reference")]
    )
    gates = []
    for panel in GROUP_PANELS:
        for scenario, metric, rule in GROUP_GATES:
            pairs, missing = group_pairs(cohorts, seeds, panel, scenario)
            # A gate averages both tasks, so neither may lack its metric.
            missing = missing or sorted(
                {
                    (panel, scenario, row["task"], row["method"], f"no {metric}")
                    for cell in pairs
                    for pair in cell
                    for row in pair
                    if row.get(metric) is None or not np.isfinite(row[metric])
                }
            )
            result = None if missing else paired_interval(pairs, metric)
            if result is None:
                outcome = "inconclusive"
            else:
                _, low, high = result
                met = high < 0 if rule == "upper < 0" else low >= -0.05
                outcome = "met" if met else "not met"
            gates.append(
                {
                    "panel": panel,
                    "scenario": scenario,
                    "metric": metric,
                    "rule": rule,
                    "interval": result,
                    "outcome": outcome,
                    "unmatched": missing,
                }
            )
    # The null design has no gate, but its fits must be complete and on target too.
    null_complete = not any(
        group_pairs(cohorts, seeds, panel, "group_null")[1] for panel in GROUP_PANELS
    )
    return {
        "adopt": null_complete and all(gate["outcome"] == "met" for gate in gates),
        "gates": gates,
    }
