"""Summarize committed benchmark results with seed bootstrap intervals."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = (
    ("recall", "Recall"),
    ("group_recall", "Group recall"),
    ("false_selections", "False selections"),
    ("held_out_loss", "Held-out loss"),
    ("all_features_loss", "All features loss"),
    ("true_features_loss", "True features loss"),
    ("wall_seconds", "Seconds"),
    ("peak_rss_bytes", "Peak RSS MiB"),
    ("trees_fitted", "Trees fitted"),
)


def interval(values):
    values = np.asarray(values, dtype=float)
    boot = (
        np.random.default_rng(42).choice(values, size=(2_000, len(values))).mean(axis=1)
    )
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def comparison_group(method, rows, seed_count, target):
    if method == "MRMR":
        return "fixed budget"
    seeds = {row["seed"] for row in rows}
    if len(seeds) == seed_count and all(
        abs(row["trees_fitted"] - target) <= target / 21 for row in rows
    ):
        return "matched trees"
    return "unmatched"


def render(directory):
    payload = json.loads((directory / "results.json").read_text())
    protocol = payload["protocol"]
    groups = defaultdict(list)
    unavailable = set()
    exploratory = set()
    for row in payload["results"]:
        if row["status"] == "unavailable":
            unavailable.add((row["method"], row["reason"]))
            continue
        groups[(row["scenario"], row["task"], row["method"])].append(row)
        exploratory.update(
            (row["scenario"], row["method"], reason) for reason in row["exploratory"]
        )

    lines = [
        "# Feature selection benchmark",
        "",
        (
            f"Profile `{protocol['profile']}` on ARFS source `{protocol['git_sha']}`. "
            f"{len(payload['results'])} cells recorded."
        ),
        (
            f"CPU {protocol['cpu']}. Target {protocol['tree_budget']} trees per cell. "
            f"One estimator thread and up to {protocol['workers']} concurrent cells."
        ),
        "",
        (
            "GrootCV and VariableImportance use fixed LightGBM boosting rounds. "
            "The benchmark disables their early-stopping callbacks to match fitted tree counts. "
            "The Exploratory column flags results with caveats described below."
        ),
        "",
        (
            "Each cell reports the mean and 95% percentile bootstrap interval across seeds. "
            "Classification uses log loss, regression uses mean squared error, and Poisson "
            "uses exposure-weighted mean deviance. Compare losses within a scenario and task."
        ),
        "",
    ]
    for comparison in ("matched trees", "unmatched", "fixed budget"):
        headings = [
            "Scenario",
            "Task",
            "Method",
            "Seeds",
            "Exploratory",
            *(title for _, title in METRICS),
        ]
        lines.extend(
            [
                f"## {comparison.capitalize()}",
                "",
                "| " + " | ".join(headings) + " |",
                "| " + " | ".join(["---"] * len(headings)) + " |",
            ]
        )
        for (scenario, task, method), rows in sorted(groups.items()):
            if (
                comparison_group(
                    method, rows, protocol["seeds_per_cell"], protocol["tree_budget"]
                )
                != comparison
            ):
                continue
            cells = [
                scenario,
                task,
                method,
                str(len(rows)),
                "Yes" if any(row["exploratory"] for row in rows) else "",
            ]
            for metric, _ in METRICS:
                scale = 1024**2 if metric == "peak_rss_bytes" else 1
                values = [
                    row[metric] / scale for row in rows if row[metric] is not None
                ]
                cells.append(
                    "{:.3g} [{:.3g}, {:.3g}]".format(*interval(values))
                    if values
                    else "NA"
                )
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    if unavailable:
        lines.extend(["## Unavailable methods", ""])
        lines.extend(f"- {method} — {reason}" for method, reason in sorted(unavailable))
        lines.append("")
    if exploratory:
        lines.extend(["## Exploratory results", ""])
        lines.extend(
            f"- {scenario}, {method} — {reason}"
            for scenario, method, reason in sorted(exploratory)
        )
        lines.append("")

    path = directory / "summary.md"
    path.write_text("\n".join(lines))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(render(parser.parse_args().directory))


if __name__ == "__main__":
    main()
