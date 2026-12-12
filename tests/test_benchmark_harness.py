"""Selection benchmark tests, runnable against the installed wheel."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SIGNAL_DESIGNS = (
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


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    return importlib.import_module("selection")


@pytest.mark.parametrize(
    ("scenario", "task"),
    [
        (scenario, task)
        for scenario in SIGNAL_DESIGNS
        for task in (
            ("poisson",) if scenario == "poisson" else ("regression", "classification")
        )
    ],
)
def test_signal_designs_beat_the_intercept_only_model(harness, scenario, task):
    truth_loss, null_loss = [], []
    for seed in range(3):
        data = harness.data(task, scenario, seed, rows=800)
        X, y, w, groups, relevant = data
        truth = set().union(*relevant)
        train, test, folds = harness.split(task, scenario, seed, data)
        assert set(train).isdisjoint(test)
        if groups is not None:
            assert set(groups[train]).isdisjoint(groups[test])
            for fit, valid in folds:
                assert set(groups[train[fit]]).isdisjoint(groups[train[valid]])
        if scenario == "temporal":
            assert train.max() < test.min()
            assert all(fit.max() < valid.min() for fit, valid in folds)
        if scenario == "rare":
            assert 0 < X.x0.mean() <= 0.01
        enc = harness.OrdinalEncoderPandas(return_pandas_categorical=True)
        inputs = (
            task,
            seed,
            enc.fit_transform(X.iloc[train]),
            enc.transform(X.iloc[test]),
            y.iloc[train],
            y.iloc[test],
            None if w is None else w[train],
            None if w is None else w[test],
        )
        truth_loss.append(
            harness.predict_loss(*inputs, [name for name in X if name in truth])
        )
        null_loss.append(harness.predict_loss(*inputs, []))
    assert np.mean(truth_loss) < np.mean(null_loss)


def test_metrics_hand_computed(harness):
    null = harness.data("regression", "null", 0, rows=800)
    assert null.relevant == ()
    assert harness.selection_metrics(["x0", "x1"], ()) == {
        "recall": None,
        "group_recall": None,
        "false_selections": 2,
    }
    truth = (frozenset({"first", "proxy"}), frozenset({"other"}))
    assert harness.selection_metrics(["proxy", "noise"], truth) == {
        "recall": 1 / 3,
        "group_recall": 1 / 2,
        "false_selections": 1,
    }


def test_worker_peak_memory_excludes_parent_allocation():
    path = str(ROOT / "benchmarks")
    load_measurement = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from learners import peak_rss_bytes\n"
    )
    parent = (
        load_measurement + "import subprocess\n"
        "size = 128 * 1024**2\n"
        "buffer = bytearray(size)\n"
        "buffer[::4096] = b'x' * (size // 4096)\n"
        f"command = [sys.executable, '-I', '-c', {load_measurement!r}"
        " + 'print(peak_rss_bytes())', sys.argv[1]]\n"
        "print(peak_rss_bytes(), int(subprocess.check_output(command)))\n"
    )
    output = subprocess.check_output(
        [sys.executable, "-I", "-c", parent, path],
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
        timeout=30,
        text=True,
    )
    parent_peak, worker_peak = (int(value) for value in output.split())
    assert 0 < worker_peak < parent_peak - 64 * 1024**2


def test_smoke_worker_and_report(harness, monkeypatch, tmp_path):
    jobs = [
        cell
        for cell in harness.cells("smoke")
        if cell["scenario"] == "signal"
        and cell["task"] == "regression"
        and cell["method"] in {"GrootCV", "VariableImportance"}
    ]
    assert [job["seed"] for job in jobs] == [0, 0, 1, 1]
    monkeypatch.setattr(harness, "cells", lambda profile: jobs)
    monkeypatch.setattr(
        harness,
        "metadata",
        lambda profile: {
            "profile": profile,
            "git_sha": "test",
            "tree_budget": 96,
            "seeds_per_cell": 2,
            "workers": 1,
            "cpu": "test",
        },
    )
    result = harness.run("smoke", tmp_path)
    records = json.loads(result.read_text())["results"]
    assert len(records) == 4
    for cell, row in zip(jobs, records, strict=True):
        assert row["status"] == "ok"
        assert 92 <= row["trees_fitted"] <= 100
        assert row["peak_rss_bytes"] > 0
        assert all(
            np.isfinite(row[field])
            for field in ("true_features_loss", "all_features_loss", "held_out_loss")
        )
        repeated = harness.run_cell(cell)
        assert repeated["selected"] == row["selected"]
    report = importlib.import_module("report").render(tmp_path).read_text()
    assert "GrootCV" in report
    assert "VariableImportance" in report
    assert "disables their early-stopping callbacks" in report
    assert "95%" in report


def test_resume_retries_unavailable_cells_without_repeating_successes(
    harness, monkeypatch, tmp_path
):
    jobs = [
        {"scenario": "signal", "task": "regression", "seed": 0, "method": method}
        for method in ("GrootCV", "PowerShap")
    ]
    calls = []
    powershap_available = False

    def run_worker(command, *, input, **kwargs):
        cell = json.loads(input)
        method = cell["method"]
        calls.append(method)
        status = (
            "unavailable" if method == "PowerShap" and not powershap_available else "ok"
        )
        return subprocess.CompletedProcess(
            command, 0, stdout=json.dumps({**cell, "status": status}), stderr=""
        )

    monkeypatch.setattr(harness, "cells", lambda profile: jobs)
    monkeypatch.setattr(harness, "metadata", lambda profile: {"workers": 1})
    monkeypatch.setattr(harness.subprocess, "run", run_worker)

    result = harness.run("smoke", tmp_path)
    assert json.loads(result.read_text())["results"] == [
        {**jobs[0], "status": "ok"},
        {**jobs[1], "status": "unavailable"},
    ]

    powershap_available = True
    harness.run("smoke", tmp_path)
    assert json.loads(result.read_text())["results"] == [
        {**job, "status": "ok"} for job in jobs
    ]
    harness.run("smoke", tmp_path)
    assert calls == ["GrootCV", "PowerShap", "PowerShap"]


def test_method_budget_uses_every_seed_in_a_scenario(harness):
    comparison_group = importlib.import_module("report").comparison_group
    rows = [
        {"seed": 0, "trees_fitted": 96, "exploratory": ["ignores observation weights"]},
        {"seed": 1, "trees_fitted": 94, "exploratory": []},
    ]
    assert comparison_group("GrootCV", rows[:1], 2, 96) == "unmatched"
    assert comparison_group("GrootCV", rows, 2, 96) == "matched trees"
    rows[1]["trees_fitted"] = 120
    assert comparison_group("GrootCV", rows, 2, 96) == "unmatched"


def check_complete_smoke_run(directory):
    sys.path.insert(0, str(ROOT / "benchmarks"))
    selection = importlib.import_module("selection")
    payload = json.loads((directory / "results.json").read_text())
    assert payload["protocol"]["profile"] == "smoke"
    keys = ("scenario", "task", "method", "seed")
    expected = {tuple(cell[key] for key in keys) for cell in selection.cells("smoke")}
    actual = [tuple(row[key] for key in keys) for row in payload["results"]]
    assert len(actual) == len(expected)
    assert set(actual) == expected
    assert all(row["status"] == "ok" for row in payload["results"])
    assert "95%" in (directory / "summary.md").read_text()


if __name__ == "__main__":
    check_complete_smoke_run(Path(sys.argv[1]))
