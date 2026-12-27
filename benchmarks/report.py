"""Summarize committed benchmark results with seed bootstrap intervals."""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decisions
from designs import DEPENDENT_SCENARIOS, GROUP_SCENARIOS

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


def format_interval(result):
    return "NA" if result is None else "{:.3g} [{:.3g}, {:.3g}]".format(*result)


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
    if protocol["profile"] in {"decision", "m04-decision"}:
        return render_decision(directory, payload)
    if protocol["profile"] == "m03-ablation":
        return render_ablation(directory, payload)
    if protocol["profile"] == "m03-groups":
        raise ValueError("The m03-groups report needs --reference.")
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
                    "{:.3g} [{:.3g}, {:.3g}]".format(*decisions.interval(values))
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
    lines.extend(null_rates(payload["results"]))
    if protocol["profile"] == "full":
        lines.extend(compare_baseline(payload["results"]))

    path = directory / "summary.md"
    path.write_text("\n".join(lines))
    return path


def null_rates(rows):
    groups = defaultdict(list)
    for row in rows:
        if (
            row["status"] == "ok"
            and row["scenario"] in {"null", "group_null"}
            and "false_selections" in row
        ):
            key = row.get("panel", ""), row["scenario"], row["task"], row["method"]
            groups[key].append(row["false_selections"])
    if not groups:
        return []
    lines = [
        "## Null runs with a selection",
        "",
        "| Panel | Scenario | Task | Method | Runs with a selection | Runs | Share |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (panel, scenario, task, method), counts in sorted(groups.items()):
        any_selected = sum(count > 0 for count in counts)
        lines.append(
            f"| {panel or 'Established'} | {scenario} | {task} | {method} | {any_selected} | {len(counts)} | {any_selected / len(counts):.1%} |"
        )
    return [*lines, ""]


def compare_baseline(rows):
    baseline_path = (
        Path(__file__).resolve().parent / "results/baseline-8daac1e/results.json"
    )
    baseline = json.loads(baseline_path.read_text())["results"]

    def key(row):
        return tuple(row[name] for name in ("method", "scenario", "task", "seed"))

    before = {key(row): row for row in baseline if row["status"] == "ok"}
    common = defaultdict(list)
    for row in rows:
        previous = before.get(key(row))
        if row["status"] == "ok" and previous is not None:
            common[row["method"], row["task"]].append((row, previous))

    lines = [
        "## Established M01 baseline",
        "",
        (
            "Each row compares common scenario, task and seed cells with the M01 results. "
            "The loss column uses the units of its task."
        ),
        "",
        "| Method | Task | Common cells | Changed selections | Mean change in false selections | Mean change in loss |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for (method, task), pairs in sorted(common.items()):
        changed = sum(a["selected"] != b["selected"] for a, b in pairs)
        false = sum(
            a["false_selections"] - b["false_selections"] for a, b in pairs
        ) / len(pairs)
        loss = sum(a["held_out_loss"] - b["held_out_loss"] for a, b in pairs) / len(
            pairs
        )
        lines.append(
            f"| {method} | {task} | {len(pairs)} | {changed} | {false:.3g} | {loss:.3g} |"
        )
    return [*lines, ""]


def render_decision(directory, payload):
    protocol, rows = payload["protocol"], payload["results"]
    evaluated = rows
    if protocol["profile"] != "m04-decision":
        # M02 registered the tree target alone, without M04's early-stop rule.
        evaluated = [{**row, "stopped_resolved": False} for row in rows]
    result = decisions.evaluate(evaluated, protocol["seeds"])
    report_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    evaluator_sha = hashlib.sha256(Path(decisions.__file__).read_bytes()).hexdigest()
    result["report_sha256"] = report_sha
    result["evaluator_sha256"] = evaluator_sha
    (directory / "decisions.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    recommendation = result["recommendation"]
    if not result["decisive"]:
        recommendation = f"Retain {recommendation} (inconclusive comparison)"
    lines = [
        "# Shadow selection decisions",
        "",
        (
            f"ARFS source `{protocol['git_sha']}`. {len(rows)} recorded fits across seeds "
            f"{protocol['seeds'][0]}–{protocol['seeds'][-1]}."
        ),
        f"Report SHA-256 `{report_sha}`.",
        f"Evaluator SHA-256 `{evaluator_sha}`.",
        "",
        f"**R1 recommendation** {recommendation}.",
        "",
        (
            "Each interval is paired by scenario, task and seed. Scenario-task differences "
            "are averaged within each seed before bootstrapping. Differences are Leshy minus "
            "GrootCV. Loss differences are divided by the common all-feature loss for each fit."
        ),
        "",
        "| Panel | Decision | Recall | False features | Normalized loss | Serial seconds |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    unmatched = set()
    for panel, outcome in result["panels"].items():
        metrics = outcome.get("intervals", {})
        values = [
            format_interval(metrics.get(metric))
            for metric in (
                "recall",
                "false_selections",
                "held_out_loss",
                "serial_wall_seconds",
            )
        ]
        lines.append(
            "| "
            + " | ".join([panel, outcome.get("winner", outcome["status"]), *values])
            + " |"
        )
        unmatched.update(tuple(key) for key in outcome.get("unmatched", ()))

    retirement = result["retire_boostagroota"]
    reason = retirement.get("reason", "registered margins and cohort comparisons")
    action = (
        "Deprecation meets the registered criteria"
        if retirement["eligible"]
        else "Keep BoostAGroota"
    )
    lines.extend(["", "## R2 BoostAGroota", "", f"{action} ({reason}).", ""])
    if retirement.get("margins"):
        lines.extend(
            [
                "| Trees | Family | Degradation metric | Paired interval | Margin | Met |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for panel, family, metric, summary, limit, passed in retirement["margins"]:
            lines.append(
                f"| {panel} | {family} | {metric} | {format_interval(summary)} | {limit} | {'Yes' if passed else 'No'} |"
            )
        lines.append("")
    lines.extend(f"- {blocker}" for blocker in retirement.get("blockers", ()))
    lines.extend(
        [
            "",
            "## Singleton recall beside a large noise group",
            "",
            "Differences are grouped minus individual at 192 trees. The lower bound must reach −0.05.",
            "",
            "| Method | Paired interval | Decision |",
            "| --- | --- | --- |",
        ]
    )
    for method, power in result["group_power"].items():
        if power["interval"] is None:
            status = "Inconclusive"
        else:
            status = "Pass" if power["passes"] else "Below recall margin"
        lines.append(f"| {method} | {format_interval(power['interval'])} | {status} |")
        unmatched.update(tuple(key) for key in power["unmatched"])
    if unmatched:
        lines.extend(["", "## Unmatched or missing cohorts", ""])
        lines.extend(f"- {' / '.join(key)}" for key in sorted(unmatched))
    report_rows = [with_decision_caveats(row) for row in rows]
    lines.extend(decision_metrics(report_rows, protocol["profile"]))
    lines.extend(decision_exploratory(report_rows))
    lines.extend(null_rates(rows))
    path = directory / "summary.md"
    path.write_text("\n".join(lines))
    return path


ABLATION_METRICS = (
    ("Feature recall", "recall"),
    ("Rare-signal recall", "rare_recall"),
    ("False features", "false_selections"),
    ("Loss", "held_out_loss"),
    ("All-features loss", "all_features_loss"),
    ("Normalized loss", "normalized_loss"),
    ("Trees", "trees_fitted"),
    ("Seconds", "wall_seconds"),
    ("Peak MiB", "peak_rss_bytes"),
)


def ablation_means(rows):
    """Average each metric over the fits that define it."""
    values = defaultdict(list)
    for row in rows:
        for _, metric in ABLATION_METRICS:
            if metric == "rare_recall":
                value = row["recall"] if row["scenario"] == "rare" else None
            elif metric == "normalized_loss":
                value = row["held_out_loss"] / row["all_features_loss"]
            elif metric == "peak_rss_bytes":
                value = row[metric] / 2**20
            else:
                value = row[metric]
            if value is not None:
                values[metric].append(value)
    return {metric: sum(found) / len(found) for metric, found in values.items()}


def render_ablation(directory, payload):
    protocol, rows = payload["protocol"], payload["results"]
    seeds = protocol["seeds"]
    arms = list(protocol["fit_settings"]["GrootCV"]["arms"])
    cohorts = decisions.collect(rows)
    # The registered pairs, not the observed ones, so a missing cohort prints NA.
    pairs = decisions.R1_COHORTS
    families = {
        name: [cell for cell in cells if cell in pairs]
        for name, cells in decisions.FAMILIES.items()
    }
    incomplete = {
        arm: decisions.paired_rows(
            cohorts, seeds, pairs, (arm, "GrootCV"), (arm, "GrootCV")
        )[1]
        for arm in arms
    }

    def complete_rows(arm, cells):
        if any(key[1:3] in cells for key in incomplete[arm]):
            return None
        return [row for cell in cells for row in cohorts[(arm, *cell, "GrootCV")]]

    def formatted(arm, cells, metric, digits):
        found = complete_rows(arm, cells)
        value = None if found is None else ablation_means(found).get(metric)
        return "NA" if value is None else f"{value:.{digits}g}"

    lines = [
        "# GrootCV learner ablation (M03-B B1)",
        "",
        (
            f"ARFS {protocol['arfs_build']['version']} wheel "
            f"`{protocol['arfs_build']['archive_sha256']}`, harness `{protocol['git_sha']}`. "
            f"{len(rows)} fits over {len(pairs)} scenario-task pairs and seeds "
            f"{seeds[0]}–{seeds[-1]}. Every arm uses GrootCV's default settings with "
            "the task objective, the fit and learner seeds and one thread."
        ),
        "",
        "| Panel | lgbm_params | "
        + " | ".join(label for label, _ in ABLATION_METRICS)
        + " |",
        "| --- | --- | " + " | ".join("---" for _ in ABLATION_METRICS) + " |",
    ]
    for arm in arms:
        overrides = json.dumps(protocol["fit_settings"]["GrootCV"]["arms"][arm])
        lines.append(
            f"| {arm} | `{overrides}` | "
            + " | ".join(
                formatted(arm, pairs, metric, 4) for _, metric in ABLATION_METRICS
            )
            + " |"
        )
    lines.extend(
        [
            "",
            (
                "Feature recall omits null designs. Rare-signal recall averages the rare "
                "regression and rare classification fits. Normalized loss divides each "
                "held-out loss by the all-feature loss of the same fit."
            ),
            "",
            "## Paired differences from the 8.1.1 defaults",
            "",
            (
                "Each interval is arm minus defaults, paired by scenario, task and seed. "
                "Scenario-task differences are averaged within each seed before "
                "bootstrapping (2,000 draws, RNG seed 42). Loss differences are divided by "
                "the common all-feature loss. Missing or unmatched rows print NA."
            ),
            "",
            "| Panel | Scope | Recall | False features | Normalized loss |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    scopes = {
        "all 23 pairs": pairs,
        "rare regression": [("rare", "regression")],
        "rare classification": [("rare", "classification")],
        **{name: cells for name, cells in families.items() if cells},
    }
    for arm in arms[1:]:
        for scope, cells in scopes.items():
            paired, missing = decisions.paired_rows(
                cohorts, seeds, cells, (arm, "GrootCV"), ("defaults", "GrootCV")
            )
            values = [
                format_interval(
                    None if missing else decisions.paired_interval(paired, metric)
                )
                for metric in ("recall", "false_selections", "held_out_loss")
            ]
            lines.append(f"| {arm} | {scope} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Recall and false features by scenario",
            "",
            "| Scenario | Task | "
            + " | ".join(f"{arm} recall / false" for arm in arms)
            + " |",
            "| --- | --- | " + " | ".join("---" for _ in arms) + " |",
        ]
    )
    for scenario, task in pairs:
        values = []
        for arm in arms:
            cell = [(scenario, task)]
            values.append(
                f"{formatted(arm, cell, 'recall', 3)} / "
                f"{formatted(arm, cell, 'false_selections', 3)}"
            )
        lines.append(f"| {scenario} | {task} | " + " | ".join(values) + " |")
    missing = sorted({key for keys in incomplete.values() for key in keys})
    if missing:
        lines.extend(
            [
                "",
                "## Missing, duplicate or failed cohorts",
                "",
                *(f"- {' / '.join(key)}" for key in missing),
            ]
        )
    reasons = sorted(
        {(row["scenario"], reason) for row in rows for reason in row["exploratory"]}
    )
    if reasons:
        lines.extend(
            [
                "",
                "## Exploratory conditions",
                "",
                "| Scenario | Reason |",
                "| --- | --- |",
                *(f"| {scenario} | {reason} |" for scenario, reason in reasons),
            ]
        )
    lines.append("")
    path = directory / "summary.md"
    path.write_text("\n".join(lines))
    return path


GROUP_METRICS = (
    ("Group recall", "group_recall"),
    ("Singleton recall", "singleton_recall"),
    ("False groups", "false_groups"),
    ("Noise block kept", "noise_block_selected"),
    ("False features", "false_selections"),
    ("Any group kept", "any_group"),
    ("Loss", "held_out_loss"),
    ("Trees", "trees_fitted"),
    ("Seconds", "wall_seconds"),
    ("Peak MiB", "peak_rss_mib"),
)


def render_groups(candidate_dir, reference_dir):
    """Compare grouped GrootCV fits from the candidate and reference wheels."""
    candidate, reference = (
        json.loads((path / "results.json").read_text())
        for path in (candidate_dir, reference_dir)
    )
    builds = [
        payload["protocol"].pop("arfs_build") for payload in (candidate, reference)
    ]
    protocol = candidate["protocol"]
    if protocol["profile"] != "m03-groups" or protocol != reference["protocol"]:
        raise ValueError("Both runs must use the same m03-groups protocol.")
    if builds[0]["archive_sha256"] == builds[1]["archive_sha256"]:
        raise ValueError("The candidate and reference runs used the same wheel.")
    if builds[1]["archive_sha256"] != decisions.GROUP_REFERENCE:
        raise ValueError("The reference run must use the registered 8.1.1 wheel.")
    if not builds[0]["installed"] or not re.fullmatch(
        "[0-9a-f]{64}", builds[0]["archive_sha256"] or ""
    ):
        raise ValueError("The candidate must be an installed wheel with a SHA-256.")
    seeds = list(decisions.GROUP_SEEDS)
    if protocol["seeds"] != seeds or any(
        row["rows"] != decisions.GROUP_ROWS
        for row in (*candidate["results"], *reference["results"])
    ):
        raise ValueError("Both runs must use the registered seeds and rows.")
    result = decisions.evaluate_groups(
        candidate["results"], reference["results"], seeds
    )
    result["wheels"] = {
        arm: build["archive_sha256"]
        for arm, build in zip(("candidate", "reference"), builds, strict=True)
    }
    result["report_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["evaluator_sha256"] = hashlib.sha256(
        Path(decisions.__file__).read_bytes()
    ).hexdigest()
    (candidate_dir / "decisions.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

    lines = [
        "# GrootCV group references (M03-C C3)",
        "",
        (
            f"Candidate wheel `{result['wheels']['candidate']}`, reference 8.1.1 wheel "
            f"`{result['wheels']['reference']}`, harness `{protocol['git_sha']}`. "
            f"Seeds {seeds[0]}–{seeds[-1]}. The `groups` panel is matched at 192 trees; "
            "`group_defaults` uses GrootCV's default settings and is not matched."
        ),
        "",
        f"**{'All gates are met' if result['adopt'] else 'Adoption is not supported'}.**",
        "",
        (
            "Each interval is candidate minus reference, paired by seed after averaging "
            "the two tasks (2,000 bootstrap draws, RNG seed 42)."
        ),
        "",
        "| Panel | Scenario | Metric | Paired interval | Rule | Outcome |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for gate in result["gates"]:
        lines.append(
            f"| {gate['panel']} | {gate['scenario']} | {gate['metric']} | "
            f"{format_interval(gate['interval'])} | {gate['rule']} | {gate['outcome']} |"
        )

    rows = [
        *decisions.group_rows(candidate["results"], "candidate"),
        *decisions.group_rows(reference["results"], "reference"),
    ]
    cohorts = decisions.collect(rows)
    differences = ("false_groups", "false_selections", "held_out_loss", "wall_seconds")
    lines.extend(
        [
            "",
            "## Other paired differences",
            "",
            (
                "These carry no gate. Loss is divided by the common all-feature loss. "
                "Seconds come from concurrent workers."
            ),
            "",
            "| Panel | Scenario | False groups | False features | Normalized loss | Seconds |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    unmatched = set()
    for panel in decisions.GROUP_PANELS:
        for scenario in GROUP_SCENARIOS:
            pairs, missing = decisions.group_pairs(cohorts, seeds, panel, scenario)
            unmatched.update(missing)
            values = [
                format_interval(
                    None if missing else decisions.paired_interval(pairs, metric)
                )
                for metric in differences
            ]
            lines.append(f"| {panel} | {scenario} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## Results by wheel",
            "",
            (
                "Means over seeds. `Any group kept` is the share of fits that select at "
                "least one group. Widths and rows are those of the training matrices."
            ),
            "",
            "| Panel | Scenario | Task | Wheel | Fits | "
            + " | ".join(label for label, _ in GROUP_METRICS)
            + " | Augmented widths | Training rows |",
            "| " + " | ".join(["---"] * (len(GROUP_METRICS) + 7)) + " |",
        ]
    )
    for (panel, scenario, task, arm), cohort in sorted(cohorts.items()):
        done = [
            {
                **row,
                "any_group": int(row["selected_groups"] > 0),
                "peak_rss_mib": row["peak_rss_bytes"] / 2**20,
            }
            for row in cohort
            if row["status"] == "ok"
        ]
        values = []
        for _, metric in GROUP_METRICS:
            found = [row[metric] for row in done if row.get(metric) is not None]
            values.append(f"{sum(found) / len(found):.4g}" if found else "NA")
        shapes = [shape for row in done for shape in row["fit_shapes"]]
        for axis in (1, 0):
            sizes = sorted({shape[axis] for shape in shapes})
            values.append(
                "–".join(map(str, sorted({sizes[0], sizes[-1]}))) if sizes else "NA"
            )
        lines.append(
            f"| {panel} | {scenario} | {task} | {arm} | {len(done)} | "
            + " | ".join(values)
            + " |"
        )
    if unmatched:
        lines.extend(["", "## Unmatched or missing cohorts", ""])
        lines.extend(f"- {' / '.join(key)}" for key in sorted(unmatched))
    lines.extend(["", *decision_exploratory(rows)])
    path = candidate_dir / "summary.md"
    path.write_text("\n".join(lines))
    return path


def with_decision_caveats(row):
    scenario, method = row["scenario"], row["method"]
    if scenario in DEPENDENT_SCENARIOS and method in {"Leshy", "BoostAGroota"}:
        reason = "random internal validation splits do not respect groups or time"
    elif scenario in {"weighted", "poisson"} and method == "BoostAGroota":
        reason = (
            "shadow columns shuffle feature values across differently weighted rows"
        )
    else:
        return row
    # These are properties of the benchmark protocol. Preserve the fit records.
    return {**row, "exploratory": [*row.get("exploratory", ()), reason]}


def decision_metrics(rows, profile):
    metrics = (
        "recall",
        "group_recall",
        "singleton_recall",
        "false_selections",
        "false_groups",
        "held_out_loss",
        "wall_seconds",
        "peak_rss_bytes",
        "trees_fitted",
    )
    groups = defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            continue
        key = row["panel"], row["scenario"], row["task"], row["method"]
        if row["method"] == "GroupedPermutation":
            for mode, comparison in row["comparisons"].items():
                groups[(*key[:3], f"GroupedPermutation ({mode} count)")].append(
                    {**row, **comparison}
                )
        else:
            groups[key].append(row)
    # M02 rows predate this field, and their report must not change.
    stops = any("stopped_resolved" in row for row in rows)
    stop_note = (
        [
            (
                "Stopped resolved counts the fits that stopped because every unit was decided. "
                + (
                    "Such a fit matches its target with fewer trees."
                    if profile == "m04-decision"
                    else "This profile still matches them by tree count alone."
                )
            ),
            "",
        ]
        if stops
        else []
    )
    lines = [
        "",
        "## Scenario and method results",
        "",
        (
            "Grouped permutation takes the same number of ranked groups as the named SHAP fit. "
            "Its runtime includes repeated validation scoring. Held-out losses use task-specific units."
        ),
        "",
        *stop_note,
        "| Panel | Scenario | Task | Method | Seeds | Exploratory | Feature recall | Group recall | Singleton recall | False features | False groups | Loss | Seconds | Peak MiB | Trees |"
        + (" Stopped resolved |" if stops else ""),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        + (" --- |" if stops else ""),
    ]
    for key, cohort in sorted(groups.items()):
        values = []
        for metric in metrics:
            scale = 1024**2 if metric == "peak_rss_bytes" else 1
            data = [
                row[metric] / scale for row in cohort if row.get(metric) is not None
            ]
            values.append(format_interval(decisions.interval(data) if data else None))
        if stops:
            resolved = sum(row.get("stopped_resolved", False) for row in cohort)
            values.append(f"{resolved}/{len(cohort)}")
        exploratory = "Yes" if any(row.get("exploratory") for row in cohort) else ""
        lines.append(
            "| " + " | ".join([*key, str(len(cohort)), exploratory, *values]) + " |"
        )
    return [*lines, ""]


def decision_exploratory(rows):
    reasons = set()
    for row in rows:
        fitted = set(row.get("fit_exploratory_reasons", ()))
        for reason in row.get("exploratory", ()):
            source = "Fit" if reason in fitted else "Benchmark"
            reasons.add(
                (
                    row["panel"],
                    row["scenario"],
                    row["task"],
                    row["method"],
                    source,
                    reason,
                )
            )
    if not reasons:
        return []
    return [
        "## Exploratory conditions",
        "",
        "| Panel | Scenario | Task | Method | Source | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
        *("| " + " | ".join(reason) + " |" for reason in sorted(reasons)),
        "",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="reference results for the m03-groups profile"
    )
    args = parser.parse_args()
    if args.reference:
        print(render_groups(args.directory, args.reference))
    else:
        print(render(args.directory))


if __name__ == "__main__":
    main()
