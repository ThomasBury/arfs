"""Harness checks for the registered M03-B learner ablation."""

import importlib
import json
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    return importlib.import_module("selection")


def test_ablation_cells_cover_every_arm_pair_and_seed_once(harness):
    cells = list(harness.cells("m03-ablation"))
    keys = Counter(
        (cell["panel"], cell["scenario"], cell["task"], cell["seed"]) for cell in cells
    )
    assert len(cells) == 5 * 23 * 20 == len(keys)
    assert set(keys.values()) == {1}
    assert {cell["method"] for cell in cells} == {"GrootCV"}
    assert {cell["rows"] for cell in cells} == {2400}
    for cell in cells:
        assert cell["lgbm_params"] == harness.ABLATION_ARMS[cell["panel"]]


def test_ablation_overrides_reach_default_grootcv_without_replacing_its_seed(harness):
    selector = harness.decision_selector(
        "GrootCV", "regression", 7, "defaults", None, None, {"min_data_in_leaf": 3}
    )
    assert selector.lgbm_params == {"seed": 7, "min_data_in_leaf": 3}
    assert selector.folds is None
    assert selector.n_iter == 5
    plain = harness.decision_selector(
        "GrootCV", "regression", 7, "defaults", None, None
    )
    assert plain.lgbm_params == {"seed": 7}


def test_ablation_worker_keeps_early_stopping_and_records_its_arm(harness, monkeypatch):
    built = []
    original = harness.decision_selector
    stopping = type(lgb.early_stopping(1, verbose=False))
    found = []
    train = lgb.train

    def record_train(*args, callbacks=None, **kwargs):
        found.append(any(isinstance(item, stopping) for item in callbacks or ()))
        return train(*args, callbacks=callbacks, **kwargs)

    monkeypatch.setattr(lgb, "train", record_train)

    def record(*args):
        built.append(args)
        return original(*args)

    monkeypatch.setattr(harness, "decision_selector", record)
    cell = {
        "panel": "leaf3_bin1",
        "scenario": "rare",
        "task": "regression",
        "seed": 0,
        "method": "GrootCV",
        "rows": 400,
        "lgbm_params": {"min_data_in_leaf": 3, "min_data_in_bin": 1},
    }
    row = harness.run_cell(cell)
    method, task, seed, panel, folds, groups, overrides = built[0]
    assert (method, task, seed, panel, folds, groups) == (
        "GrootCV",
        "regression",
        0,
        "defaults",
        None,
        None,
    )
    assert overrides == cell["lgbm_params"]
    assert row["status"] == "ok"
    assert row["panel"] == "leaf3_bin1"
    assert row["lgbm_params"] == cell["lgbm_params"]
    # Default settings keep LightGBM early stopping on every fold.
    assert found and all(found)
    assert row["trees_fitted"] > 0


def _row(arm, scenario, task, seed, recall, false, loss):
    return {
        "panel": arm,
        "scenario": scenario,
        "task": task,
        "seed": seed,
        "method": "GrootCV",
        "status": "ok",
        "lgbm_params": {},
        "recall": recall,
        "false_selections": false,
        "held_out_loss": loss,
        "all_features_loss": 2.0,
        "trees_fitted": 10,
        "wall_seconds": 1.0,
        "peak_rss_bytes": 2**20,
        "exploratory": [],
    }


def _ablation(report, tmp_path, rows):
    protocol = {
        "profile": "m03-ablation",
        "seeds": [0, 1],
        "git_sha": "0" * 40,
        "arfs_build": {"version": "8.1.1", "archive_sha256": "1" * 64},
        "fit_settings": {
            "GrootCV": {
                "arms": {"defaults": {}, "leaf3": {"min_data_in_leaf": 3}},
                "settings": "defaults",
            }
        },
    }
    (tmp_path / "results.json").write_text(
        json.dumps({"protocol": protocol, "results": rows})
    )
    return report.render(tmp_path).read_text()


def _complete_rows(decisions):
    rows = []
    for scenario, task in decisions.R1_COHORTS:
        rare = (scenario, task) == ("rare", "regression")
        recall = None if scenario == "null" else 1.0
        for seed in (0, 1):
            rows += [
                _row(
                    "defaults",
                    scenario,
                    task,
                    seed,
                    0.0 if rare else recall,
                    0,
                    2.0 if rare else 1.0,
                ),
                _row("leaf3", scenario, task, seed, recall, int(rare), 1.0),
            ]
    return rows


def test_ablation_report_pairs_each_arm_with_defaults(harness, tmp_path):
    report = importlib.import_module("report")
    decisions = importlib.import_module("decisions")
    summary = _ablation(report, tmp_path, _complete_rows(decisions))

    assert "| leaf3 | rare regression | 1 [1, 1] | 1 [1, 1] | -0.5 [-0.5, -0.5] |" in (
        summary
    )
    assert "| leaf3 | rare classification | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |" in (
        summary
    )
    assert "| rare | regression | 0 / 0 | 1 / 1 |" in summary
    assert "Missing, duplicate or failed" not in summary


@pytest.mark.parametrize("arms", [("defaults", "leaf3"), ("leaf3",)])
def test_ablation_report_prints_na_for_a_missing_cohort(harness, tmp_path, arms):
    report = importlib.import_module("report")
    decisions = importlib.import_module("decisions")
    rows = [
        row
        for row in _complete_rows(decisions)
        if not (
            row["panel"] in arms
            and (row["scenario"], row["task"]) == ("clustered", "regression")
        )
    ]
    summary = _ablation(report, tmp_path, rows)

    assert "| leaf3 | all 23 pairs | NA | NA | NA |" in summary
    assert "| leaf3 | clustered | NA | NA | NA |" in summary
    assert "| leaf3 | rare regression | 1 [1, 1] | 1 [1, 1] | -0.5 [-0.5, -0.5] |" in (
        summary
    )
    assert summary.count("| leaf3 | `") == 1
    assert '| leaf3 | `{"min_data_in_leaf": 3}` | NA | NA |' in summary
    assert "- leaf3 / clustered / regression / GrootCV" in summary
    defaults_row = next(
        line for line in summary.splitlines() if line.startswith("| defaults | `")
    )
    assert ("NA" in defaults_row) == ("defaults" in arms)


def test_ablation_report_treats_a_failed_row_as_missing(harness, tmp_path):
    report = importlib.import_module("report")
    decisions = importlib.import_module("decisions")
    rows = _complete_rows(decisions)
    rows[0] = {**rows[0], "status": "failed"}
    summary = _ablation(report, tmp_path, rows)
    assert "| leaf3 | all 23 pairs | NA | NA | NA |" in summary
