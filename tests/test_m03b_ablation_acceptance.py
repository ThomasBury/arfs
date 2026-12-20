"""Frozen acceptance tests for PLAN.md M03-B, step B1.

Interface assumptions beyond the plan and the M02 result format:

* `protocol.git_sha` identifies the harness commit used in the directory name.
  `harness_files` maps paths relative to benchmarks/ to their SHA-256 digests
  at that commit.
* `panel` identifies the arm as defaults, leaf3, leaf10, leaf3_bin1 or
  leaf10_bin1. Each row's `lgbm_params` records the explicit overrides,
  with an empty object for defaults.
* The summary has a Markdown table with one row per arm under `Panel`.
  It uses the M02 metric headings (including `Loss` for held-out loss) and
  adds `All-features loss`, `Normalized loss` and `Rare-signal recall`.
"""

import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
PROFILE = "m03-ablation"
SEEDS = list(range(20))
ARMS = {
    "defaults": {},
    "leaf3": {"min_data_in_leaf": 3},
    "leaf10": {"min_data_in_leaf": 10},
    "leaf3_bin1": {"min_data_in_leaf": 3, "min_data_in_bin": 1},
    "leaf10_bin1": {"min_data_in_leaf": 10, "min_data_in_bin": 1},
}
WHEEL_SHA256 = "f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a"
SUMMARY_METRICS = {
    "Feature recall",
    "Rare-signal recall",
    "False features",
    "Loss",
    "All-features loss",
    "Normalized loss",
    "Trees",
    "Seconds",
    "Peak MiB",
}


def _run(*args):
    completed = subprocess.run(
        args, cwd=ROOT, capture_output=True, check=False, timeout=60
    )
    assert completed.returncode == 0, (
        f"{args} exited with {completed.returncode}: "
        f"{(completed.stderr or completed.stdout).decode()}"
    )
    return completed.stdout


def _check_protocol(protocol, run_name):
    assert protocol["profile"] == PROFILE
    assert protocol["seeds"] == SEEDS
    assert all(type(seed) is int for seed in protocol["seeds"])

    build = protocol["arfs_build"]
    assert build["version"] == "8.1.1"
    assert build["installed"] is True
    assert build["archive_sha256"] == WHEEL_SHA256

    commit = protocol["git_sha"]
    assert re.fullmatch(r"[0-9a-f]{40}", commit), commit
    revision = run_name.removeprefix("m03-")
    assert revision and commit.startswith(revision), (run_name, commit)
    hashes = protocol["harness_files"]
    assert {"selection.py", "report.py"} <= hashes.keys()
    for path, digest in hashes.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), path


def _check_rows(rows, scenario_tasks):
    expected = Counter(
        (arm, scenario, task, seed)
        for arm, (scenario, task), seed in product(ARMS, scenario_tasks, SEEDS)
    )
    observed = Counter(
        (row["panel"], row["scenario"], row["task"], row["seed"]) for row in rows
    )
    assert observed == expected, (
        f"Missing rows: {(expected - observed).most_common(10)}. "
        f"Unexpected or duplicate rows: {(observed - expected).most_common(10)}."
    )
    for row in rows:
        arm, scenario, task, seed = (
            row[key] for key in ("panel", "scenario", "task", "seed")
        )
        cell = (arm, scenario, task, seed)
        assert type(seed) is int, cell
        assert row["method"] == "GrootCV", cell
        assert row["status"] == "ok", cell
        overrides = row["lgbm_params"]
        assert overrides == ARMS[arm], cell
        assert all(type(value) is int for value in overrides.values()), cell

        recall = row["recall"]
        if scenario == "null":
            assert recall is None, cell
        else:
            assert type(recall) in (int, float) and 0 <= recall <= 1, cell
        for field in ("false_selections", "trees_fitted", "peak_rss_bytes"):
            assert type(row[field]) is int and row[field] >= 0, (cell, field)
        for field in ("held_out_loss", "all_features_loss", "wall_seconds"):
            value = row[field]
            assert (
                type(value) in (int, float) and math.isfinite(value) and value >= 0
            ), (
                cell,
                field,
            )


def _check_summary(summary):
    columns = []
    reported_arms = []
    for line in summary.splitlines():
        if not line.startswith("|"):
            columns = []
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if ({"Panel"} | SUMMARY_METRICS) <= set(cells):
            columns = cells
        elif columns and not re.fullmatch(r"[:| -]+", line):
            row = dict(zip(columns, cells, strict=True))
            arm = row["Panel"]
            reported_arms.append(arm)
            for metric in sorted(SUMMARY_METRICS):
                # M02 can append a bootstrap interval to the point estimate.
                estimate = row[metric].partition("[")[0].strip()
                assert estimate and math.isfinite(float(estimate)), (
                    arm,
                    metric,
                    row[metric],
                )
    assert Counter(reported_arms) == Counter(ARMS.keys()), reported_arms


def test_selection_cli_offers_m03_ablation():
    help_text = _run(sys.executable, "-B", "benchmarks/selection.py", "--help").decode()
    choices = re.search(r"--profile\s+\{([^}]+)\}", help_text)
    assert choices is not None, help_text
    assert PROFILE in choices[1].split(","), f"Missing {PROFILE} in --profile choices"


def test_committed_b1_ablation_results_and_report(tmp_path):
    paths = (
        _run(
            "git",
            "ls-files",
            "-z",
            "--",
            ":(glob)benchmarks/results/m03-*/ablation/results.json",
        )
        .decode()
        .split("\0")[:-1]
    )
    assert paths, "Missing committed benchmarks/results/m03-*/ablation/results.json"

    baseline = json.loads((RESULTS / "m02-b5500ee/decision/results.json").read_bytes())
    scenario_tasks = {
        (row["scenario"], row["task"])
        for row in baseline["results"]
        if row["panel"] == "defaults" and row["method"] == "GrootCV"
    }
    assert len(scenario_tasks) == 23

    for path in paths:
        source = ROOT / path
        payload = json.loads(source.read_bytes())
        _check_protocol(payload["protocol"], source.parent.parent.name)
        _check_rows(payload["results"], scenario_tasks)

        summary = source.with_name("summary.md")
        _run("git", "ls-files", "--error-unmatch", "--", str(summary.relative_to(ROOT)))
        _check_summary(summary.read_text(encoding="utf-8"))
        scratch = tmp_path / source.parent.relative_to(RESULTS)
        scratch.mkdir(parents=True)
        shutil.copyfile(source, scratch / "results.json")
        _run(sys.executable, "-B", "benchmarks/report.py", str(scratch))
        assert (scratch / "summary.md").read_bytes() == summary.read_bytes(), summary
