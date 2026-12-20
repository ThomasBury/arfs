"""Harness checks for the registered M03-B learner ablation."""

import importlib
import json
from collections import Counter
from pathlib import Path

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
    # Default settings fit five repeats of five folds with early stopping.
    assert len(row["fit_shapes"]) >= 1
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


def test_ablation_report_pairs_each_arm_with_defaults(harness, tmp_path):
    report = importlib.import_module("report")
    arms = {"defaults": {}, "leaf3": {"min_data_in_leaf": 3}}
    rows = []
    for seed in (0, 1):
        rows += [
            _row("defaults", "rare", "regression", seed, 0.0, 0, 2.0),
            _row("leaf3", "rare", "regression", seed, 1.0, 1, 1.0),
            _row("defaults", "null", "regression", seed, None, 1, 2.0),
            _row("leaf3", "null", "regression", seed, None, 2, 2.0),
        ]
    protocol = {
        "profile": "m03-ablation",
        "seeds": [0, 1],
        "git_sha": "0" * 40,
        "arfs_build": {"version": "8.1.1", "archive_sha256": "1" * 64},
        "fit_settings": {"GrootCV": {"arms": arms, "settings": "defaults"}},
    }
    (tmp_path / "results.json").write_text(
        json.dumps({"protocol": protocol, "results": rows})
    )
    summary = report.render(tmp_path).read_text()

    assert "| defaults | `{}` | 0 | 0 | 0.5 | 2 | 2 | 1 |" in summary
    assert '| leaf3 | `{"min_data_in_leaf": 3}` | 1 | 1 | 1.5 | 1.5 | 2 | 0.75 |' in (
        summary
    )
    # Recall pairs only the rare cell; false features and loss average both cells.
    assert "| leaf3 | all pairs | 1 [1, 1] | 1 [1, 1] | -0.25 [-0.25, -0.25] |" in (
        summary
    )
    assert "| leaf3 | rare regression | 1 [1, 1] | 1 [1, 1] | -0.5 [-0.5, -0.5] |" in (
        summary
    )

    (tmp_path / "results.json").write_text(
        json.dumps({"protocol": protocol, "results": rows[:-1]})
    )
    summary = report.render(tmp_path).read_text()
    assert "| leaf3 | all pairs | NA | NA | NA |" in summary
