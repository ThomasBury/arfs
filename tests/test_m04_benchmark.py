"""Checks on the committed M04 equal-compute decision run."""

import importlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DECISION = ROOT / "benchmarks/results/m04-458fedf/decision"
# Registered in DECISIONS.md: the wheel built from the merged M03 code.
WHEEL = "d5672ba83f7e6f11634a2d5c259d3c485330a199208755f8b56fe341809dfddc"


@pytest.fixture
def load(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    return importlib.import_module


@pytest.fixture(scope="module")
def committed():
    return json.loads((DECISION / "results.json").read_text())


def test_committed_run_is_the_registered_one(load, committed):
    protocol, rows = committed["protocol"], committed["results"]
    assert protocol["profile"] == "m04-decision"
    assert protocol["seeds"] == list(range(300, 320))
    assert protocol["arfs_build"]["archive_sha256"] == WHEEL
    keys = ("panel", "scenario", "task", "seed", "method", "rows")
    cells = list(load("selection").cells("m04-decision"))
    # Each group dataset also gets one permutation comparator row.
    comparators = [
        {**cell, "method": "GroupedPermutation"}
        for cell in cells
        if cell["panel"] == "groups" and cell["method"] == "GrootCV"
    ]
    assert len(comparators) == 160
    assert Counter(tuple(row[key] for key in keys) for row in rows) == Counter(
        tuple(cell[key] for key in keys) for cell in [*cells, *comparators]
    )
    assert {row["status"] for row in rows} == {"ok"}


def test_comparator_worker_reports_its_trees(load, committed):
    # The committed comparator rows predate these two fields.
    row = next(
        row for row in committed["results"] if row["method"] == "GroupedPermutation"
    )
    keys = ("panel", "scenario", "task", "seed", "method", "rows")
    cell = {key: row[key] for key in (*keys, "selected_group_counts")}
    measured = load("selection").run_cell(cell)
    assert measured["trees_fitted"] == 192
    assert measured["stopped_resolved"] is False
    assert next(iter(measured["ranks"])) == next(iter(row["ranks"]))


def test_comparator_rerun_adds_trees_to_the_same_results(committed):
    rerun = json.loads((DECISION.parent / "comparator/results.json").read_text())
    assert rerun["protocol"]["arfs_build"]["archive_sha256"] == WHEEL
    original = [
        row for row in committed["results"] if row["method"] == "GroupedPermutation"
    ]
    assert len(original) == 160
    measured = {"wall_seconds", "peak_rss_bytes"}
    for row, again in zip(original, rerun["results"], strict=True):
        assert (again["trees_fitted"], again["stopped_resolved"]) == (192, False)
        for key in row.keys() - measured:
            assert again[key] == row[key], key


def test_committed_report_regenerates(load, tmp_path):
    shutil.copy(DECISION / "results.json", tmp_path)
    summary = load("report").render(tmp_path)

    # Later harness edits change these two hashes and nothing else.
    def without_hashes(path):
        return [
            line
            for line in path.read_text().splitlines()
            if not line.startswith(("Report SHA-256", "Evaluator SHA-256"))
        ]

    assert without_hashes(summary) == without_hashes(DECISION / "summary.md")
    found, expected = (
        json.loads((path / "decisions.json").read_text())
        for path in (tmp_path, DECISION)
    )
    for key in ("report_sha256", "evaluator_sha256"):
        del found[key], expected[key]
    assert found == expected


def test_m02_profile_keeps_its_registered_matching_rule(load, tmp_path):
    # A rerun of the M02 profile now records the stop status too.
    source = ROOT / "benchmarks/results/m02-b5500ee/decision"
    payload = json.loads((source / "results.json").read_text())
    for row in payload["results"]:
        row["stopped_resolved"] = row["method"] == "Leshy"
    (tmp_path / "results.json").write_text(json.dumps(payload))
    summary = load("report").render(tmp_path).read_text()
    assert "Such a fit matches its target" not in summary
    assert "This profile still matches them by tree count alone." in summary
    found, expected = (
        json.loads((path / "decisions.json").read_text()) for path in (tmp_path, source)
    )
    for key in ("panels", "retire_boostagroota", "group_power"):
        assert found[key] == expected[key]


def test_committed_decisions_match_the_documented_outcome():
    decisions = json.loads((DECISION / "decisions.json").read_text())
    winners = {
        panel: (result["status"], result["winner"])
        for panel, result in decisions["panels"].items()
    }
    assert winners == {
        "96": ("decisive", "Leshy"),
        "192": ("decisive", "Leshy"),
        "defaults": ("decisive", "GrootCV"),
    }
    # The panels disagree, so R1 keeps GrootCV and R2 cannot retire BoostAGroota.
    assert decisions["recommendation"] == "GrootCV"
    assert decisions["decisive"] is False
    assert decisions["retire_boostagroota"]["eligible"] is False
    assert all(
        power["passes"] and not power["unmatched"]
        for power in decisions["group_power"].values()
    )
