"""Harness checks for the registered M03-C group reference comparison."""

import copy
import importlib
import json
import shutil
from collections import Counter
from itertools import product
from pathlib import Path

import lightgbm as lgb
import pytest

ROOT = Path(__file__).resolve().parents[1]
SEEDS = list(range(200, 220))
SCENARIOS = ("group_correlated", "group_null", "group_singletons", "group_mixed")
TASKS = ("regression", "classification")
REFERENCE_WHEEL = "f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a"


@pytest.fixture
def load(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    return importlib.import_module


def test_group_cells_cover_both_panels_on_the_fresh_seeds_once(load):
    cells = list(load("selection").cells("m03-groups"))
    keys = Counter(
        (cell["panel"], cell["scenario"], cell["task"], cell["seed"]) for cell in cells
    )
    assert keys == Counter(
        product(("groups", "group_defaults"), SCENARIOS, TASKS, SEEDS)
    )
    assert {(cell["method"], cell["rows"]) for cell in cells} == {("GrootCV", 2400)}


@pytest.mark.parametrize("panel", ["groups", "group_defaults"])
def test_group_worker_fits_declared_groups_with_the_panel_settings(
    load, monkeypatch, panel
):
    harness = load("selection")
    built, stopping_used = [], []
    original, train = harness.decision_selector, lgb.train
    stopping = type(lgb.early_stopping(1, verbose=False))

    def record_train(*args, callbacks=None, **kwargs):
        stopping_used.append(any(isinstance(c, stopping) for c in callbacks or ()))
        return train(*args, callbacks=callbacks, **kwargs)

    def record(*args):
        built.append(original(*args))
        return built[-1]

    monkeypatch.setattr(lgb, "train", record_train)
    monkeypatch.setattr(harness, "decision_selector", record)
    row = harness.run_cell(
        {
            "panel": panel,
            "scenario": "group_singletons",
            "task": "regression",
            "seed": 0,
            "method": "GrootCV",
            "rows": 400,
        }
    )
    (selector,) = built
    assert selector.groups == row["declared_groups"]
    assert len(selector.groups["noise_block"]) == 8
    if panel == "groups":
        assert row["trees_fitted"] == 192 and len(stopping_used) == 3
        assert not any(stopping_used)
        assert selector.lgbm_params["min_data_in_leaf"] == 3
    else:
        assert selector.folds is None and selector.n_iter == 5
        assert selector.lgbm_params == {"seed": 0}
        assert len(stopping_used) == 25 and all(stopping_used)


def _row(panel, scenario, task, seed, block):
    declared = {"x0": ["x0"], "x1": ["x1"], "noise_block": ["x4", "x5"]}
    if scenario == "group_correlated":
        declared = {"substitutes": ["x0", "x2"], "x1": ["x1"]}
    null = scenario == "group_null"
    selected = ([] if null else ["x0", "x1"]) + (["x4", "x5"] if block else [])
    return {
        "panel": panel,
        "scenario": scenario,
        "task": task,
        "seed": seed,
        "method": "GrootCV",
        "rows": 2400,
        "status": "ok",
        "declared_groups": declared,
        "selected": selected,
        "selected_groups": len(selected) - bool(block),
        "group_recall": None if null else 1.0,
        "singleton_recall": None if null else 1.0,
        "false_groups": int(block),
        "false_selections": 2 * int(block),
        "held_out_loss": 1.0,
        "all_features_loss": 2.0,
        "train_rows": 1800,
        "fit_shapes": [[1200, 30]],
        "trees_fitted": 192,
        "wall_seconds": 1.0,
        "peak_rss_bytes": 2**20,
        "exploratory": [],
        "fit_exploratory_reasons": [],
    }


def _arm(block):
    return [
        _row(
            panel,
            scenario,
            task,
            seed,
            block and scenario == "group_singletons" and seed % 2 == 0,
        )
        for panel, scenario, task, seed in product(
            ("groups", "group_defaults"), SCENARIOS, TASKS, SEEDS
        )
    ]


@pytest.fixture
def arms():
    return _arm(False), _arm(True)


def _gate(result, panel, scenario, metric):
    (gate,) = [
        gate
        for gate in result["gates"]
        if (gate["panel"], gate["scenario"], gate["metric"])
        == (panel, scenario, metric)
    ]
    return gate


def test_gates_adopt_a_clear_improvement_and_reject_no_change(load, arms):
    evaluate = load("decisions").evaluate_groups
    candidate, reference = arms
    result = evaluate(candidate, reference, SEEDS)
    assert result["adopt"] and len(result["gates"]) == 12
    gate = _gate(result, "groups", "group_singletons", "noise_block_selected")
    assert gate["interval"][0] == pytest.approx(-0.5)

    unchanged = evaluate(reference, reference, SEEDS)
    assert not unchanged["adopt"]
    for metric in ("noise_block_selected", "false_groups"):
        for panel in ("groups", "group_defaults"):
            gate = _gate(unchanged, panel, "group_singletons", metric)
            assert gate["outcome"] == "not met"


@pytest.mark.parametrize("panel", ["groups", "group_defaults"])
@pytest.mark.parametrize(
    ("scenario", "metric"),
    [
        ("group_singletons", "singleton_recall"),
        ("group_correlated", "group_recall"),
        ("group_singletons", "group_recall"),
        ("group_mixed", "group_recall"),
    ],
)
def test_a_recall_loss_in_either_panel_blocks_adoption(
    load, arms, panel, scenario, metric
):
    candidate, reference = arms
    for row in candidate:
        if (row["panel"], row["scenario"]) == (panel, scenario) and row["seed"] < 205:
            row[metric] = 0.5
    result = load("decisions").evaluate_groups(candidate, reference, SEEDS)
    assert not result["adopt"]
    assert [
        (gate["panel"], gate["scenario"], gate["metric"])
        for gate in result["gates"]
        if gate["outcome"] != "met"
    ] == [(panel, scenario, metric)]


def _drop(rows, i):
    del rows[i]


def _duplicate(rows, i):
    rows.append(copy.deepcopy(rows[i]))


def _fail(rows, i):
    rows[i]["status"] = "unavailable"


def _other_data(rows, i):
    rows[i]["all_features_loss"] = 2.5


def _off_target(rows, i):
    rows[i]["trees_fitted"] = 192 + 10


def _stopped_short(rows, i):
    # M04 accepts a resolved early stop; the M03-C registration does not.
    rows[i].update(trees_fitted=80, stopped_resolved=True)


@pytest.mark.parametrize(
    "damage", [_drop, _duplicate, _fail, _other_data, _off_target, _stopped_short]
)
@pytest.mark.parametrize("arm", [0, 1])
def test_unusable_rows_leave_their_gates_inconclusive(load, arms, damage, arm):
    rows = arms[arm]
    index = next(
        i
        for i, row in enumerate(rows)
        if (row["panel"], row["scenario"]) == ("groups", "group_mixed")
    )
    damage(rows, index)
    result = load("decisions").evaluate_groups(*arms, SEEDS)
    assert not result["adopt"]
    affected = _gate(result, "groups", "group_mixed", "group_recall")
    assert affected["outcome"] == "inconclusive"
    assert affected["interval"] is None and affected["unmatched"]
    assert sum(gate["outcome"] == "inconclusive" for gate in result["gates"]) == 1


@pytest.mark.parametrize("value", [None, float("nan")])
@pytest.mark.parametrize("damaged", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize(
    "metric",
    ["group_recall", "singleton_recall", "false_groups"],
)
def test_a_metric_missing_from_one_task_leaves_its_gate_inconclusive(
    load, arms, value, damaged, metric
):
    for arm in damaged:
        for row in arms[arm]:
            if (row["panel"], row["scenario"], row["task"]) == (
                "groups",
                "group_singletons",
                "classification",
            ):
                row[metric] = value
    result = load("decisions").evaluate_groups(*arms, SEEDS)
    assert not result["adopt"]
    gate = _gate(result, "groups", "group_singletons", metric)
    assert gate["outcome"] == "inconclusive" and gate["interval"] is None
    assert gate["unmatched"]
    assert sum(gate["outcome"] == "inconclusive" for gate in result["gates"]) == 1


@pytest.mark.parametrize(
    "damage", [_drop, _duplicate, _fail, _other_data, _off_target, _stopped_short]
)
@pytest.mark.parametrize("arm", [0, 1])
def test_unusable_null_rows_block_adoption(load, arms, damage, arm):
    index = next(
        i
        for i, row in enumerate(arms[arm])
        if (row["panel"], row["scenario"]) == ("groups", "group_null")
    )
    damage(arms[arm], index)
    result = load("decisions").evaluate_groups(*arms, SEEDS)
    assert not result["adopt"]
    assert {gate["outcome"] for gate in result["gates"]} == {"met"}


def test_default_panel_is_not_held_to_the_tree_target(load, arms):
    for rows in arms:
        for row in rows:
            if row["panel"] == "group_defaults":
                row["trees_fitted"] = 700
    assert load("decisions").evaluate_groups(*arms, SEEDS)["adopt"]


def _write(path, rows, wheel, **protocol):
    path.mkdir()
    payload = {
        "protocol": {
            "profile": "m03-groups",
            "seeds": SEEDS,
            "git_sha": "a" * 40,
            "arfs_build": {"installed": True, "archive_sha256": wheel},
            **protocol,
        },
        "results": rows,
    }
    (path / "results.json").write_text(json.dumps(payload))
    return path


def test_report_writes_gates_and_needs_two_comparable_wheels(load, arms, tmp_path):
    report = load("report")
    candidate = _write(tmp_path / "candidate", arms[0], "c" * 64)
    reference = _write(tmp_path / "reference", arms[1], REFERENCE_WHEEL)
    summary = report.render_groups(candidate, reference).read_text()
    decision = json.loads((candidate / "decisions.json").read_text())
    assert decision["adopt"] is True
    assert decision["wheels"] == {"candidate": "c" * 64, "reference": REFERENCE_WHEEL}
    assert "All gates are met" in summary
    assert summary.count("| met |") == 12

    with pytest.raises(ValueError, match="--reference"):
        report.render(candidate)
    with pytest.raises(ValueError, match="same wheel"):
        report.render_groups(candidate, candidate)
    unregistered = _write(tmp_path / "unregistered", arms[1], "d" * 64)
    with pytest.raises(ValueError, match="registered 8.1.1 wheel"):
        report.render_groups(candidate, unregistered)
    other = _write(tmp_path / "other", arms[1], REFERENCE_WHEEL, git_sha="b" * 40)
    with pytest.raises(ValueError, match="same m03-groups protocol"):
        report.render_groups(candidate, other)


def _one_seed(payload):
    payload["protocol"]["seeds"] = [200]
    payload["results"] = [row for row in payload["results"] if row["seed"] == 200]


def _other_rows(payload):
    for row in payload["results"]:
        row["rows"] = 400


@pytest.mark.parametrize("damage", [_one_seed, _other_rows])
def test_report_rejects_runs_outside_the_registration(load, arms, tmp_path, damage):
    paths = [
        _write(tmp_path / "candidate", arms[0], "c" * 64),
        _write(tmp_path / "reference", arms[1], REFERENCE_WHEEL),
    ]
    for path in paths:
        payload = json.loads((path / "results.json").read_text())
        damage(payload)
        (path / "results.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="registered seeds and rows"):
        load("report").render_groups(*paths)
    assert not (paths[0] / "decisions.json").exists()


@pytest.mark.parametrize(
    "build",
    [
        {"installed": True, "archive_sha256": None},
        {"installed": True, "archive_sha256": "unknown"},
        {"installed": False, "archive_sha256": "c" * 64},
    ],
)
def test_report_needs_an_identified_candidate_wheel(load, arms, tmp_path, build):
    candidate = _write(tmp_path / "candidate", arms[0], None, arfs_build=build)
    reference = _write(tmp_path / "reference", arms[1], REFERENCE_WHEEL)
    with pytest.raises(ValueError, match="installed wheel with a SHA-256"):
        load("report").render_groups(candidate, reference)
    assert not (candidate / "decisions.json").exists()


def test_report_shows_incomplete_cohorts(load, arms, tmp_path):
    arms[0][:] = [row for row in arms[0] if row["scenario"] != "group_null"]
    candidate = _write(tmp_path / "candidate", arms[0], "c" * 64)
    reference = _write(tmp_path / "reference", arms[1], REFERENCE_WHEEL)
    summary = load("report").render_groups(candidate, reference).read_text()
    assert "| groups | group_null | NA | NA | NA | NA |" in summary
    assert "groups / group_null / regression / candidate" in summary


def test_committed_comparison_regenerates_and_meets_every_gate(load, tmp_path):
    source = ROOT / "benchmarks/results/m03-e1d387b/groups"
    for arm in ("candidate", "reference"):
        (tmp_path / arm).mkdir()
        shutil.copy(source / arm / "results.json", tmp_path / arm)
    summary = load("report").render_groups(
        tmp_path / "candidate", tmp_path / "reference"
    )
    committed = source / "candidate"
    assert summary.read_text() == (committed / "summary.md").read_text()
    found, expected = (
        json.loads((path / "decisions.json").read_text())
        for path in (tmp_path / "candidate", committed)
    )
    # Later harness edits change these two hashes and nothing else.
    for key in ("report_sha256", "evaluator_sha256"):
        del found[key], expected[key]
    assert found == expected
    assert found["adopt"] is True
    assert found["wheels"]["reference"] == REFERENCE_WHEEL
