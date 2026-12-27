"""Frozen acceptance checks for PLAN.md M04 using short fits and M02 artifacts.

Benchmark seams: selection.py's existing cells(profile) and metadata(profile)
give the schedule and serialized protocol because the CLI has no dry run. Its
--worker JSON response is a results.json row. decisions.json keeps the M02
cohort keys and diagnostics. The metadata check supplies a synthetic Git SHA.
Leshy._do_tests observes formal resolution; A2 bypasses only the loop's
NumPy any() guard in Leshy._select_features so the tail actually fits.
"""

import hashlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from arfs.feature_selection import Leshy

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
M02 = BENCHMARKS / "results/m02-b5500ee"
PROFILE = "m04-decision"
SEEDS = range(300, 320)
COHORT = ("panel", "scenario", "task", "method")
LEARNER_KEYS = ("num_leaves", "max_depth", "min_data_in_leaf", "min_data_in_bin")


def cli(script, *args):
    proc = subprocess.run(
        [sys.executable, "-IB", str(BENCHMARKS / script), *map(str, args)],
        env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def read_results(directory):
    return json.loads((directory / "results.json").read_bytes())


def write_m04_results(directory, m02, seeds, rows):
    protocol = dict(
        m02["protocol"], profile=PROFILE, seeds=seeds, seeds_per_cell=len(seeds)
    )
    (directory / "results.json").write_text(
        json.dumps({"protocol": protocol, "results": rows})
    )


@pytest.fixture(scope="module")
def m02():
    return read_results(M02 / "decision")


@pytest.fixture
def selection(monkeypatch, capsys):
    script = str(BENCHMARKS / "selection.py")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    benchmark = runpy.run_path(script)

    def cells(profile):
        try:
            return list(benchmark["cells"](profile))
        except KeyError as exc:
            if exc.args != (profile,):
                raise
            pytest.fail(f"selection.py has no worker schedule for {profile}")

    def worker(cell):
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", [script, "--worker"])
            patch.setattr(sys, "stdin", io.StringIO(json.dumps(cell)))
            runpy.run_path(script, run_name="__main__")
        return json.loads(capsys.readouterr().out)

    return cells, worker, benchmark["metadata"]


def cohort(row):
    return tuple(row[key] for key in COHORT)


@pytest.mark.parametrize(
    "trees,resolved,missing,matched",
    [
        pytest.param(128, True, False, True, id="resolved-underrun"),
        pytest.param(128, False, False, False, id="unresolved-underrun"),
        pytest.param(128, None, False, False, id="unreported-underrun"),
        pytest.param(202, True, False, False, id="resolved-overrun"),
        pytest.param(183, None, False, True, id="lower-tolerance"),
        pytest.param(201, False, False, True, id="upper-tolerance"),
        pytest.param(128, True, True, False, id="missing-seed"),
    ],
)
def test_report_matches_complete_r1_and_c6_cohorts(
    m02, tmp_path, trees, resolved, missing, matched
):
    seeds = [300, 301]
    r1 = ("192", "clustered", "regression", "Leshy")
    c6 = ("groups", "group_singletons", "regression", "Leshy")
    rows = []
    for source in m02["results"]:
        if source["seed"] not in (100, 101) or source["method"] == "GroupedPermutation":
            continue
        row = dict(source, seed=source["seed"] + 200)
        if row["panel"] in {"96", "192", "groups", "group_features"}:
            row["trees_fitted"] = 96 if row["panel"] == "96" else 192
        # Give the synthetic panels a clear R1 winner so R2 reaches its budget check.
        row.update(
            recall=1.0,
            false_selections=int(row["method"] != "Leshy"),
            held_out_loss=1.0,
            all_features_loss=1.0,
        )
        if cohort(row) == ("192", "clustered_noise", "regression", "Leshy"):
            row.update(trees_fitted=128, stopped_resolved=True)
        if cohort(row) in {r1, c6}:
            if missing and row["seed"] == seeds[-1]:
                continue
            row["trees_fitted"] = trees
            if resolved is not None:
                row["stopped_resolved"] = resolved
        rows.append(row)
    write_m04_results(tmp_path, m02, seeds, rows)
    cli("report.py", tmp_path)
    decisions = tmp_path / "decisions.json"
    assert decisions.is_file(), f"report.py did not write decisions.json for {PROFILE}"
    result = json.loads(decisions.read_bytes())
    panel = result["panels"]["192"]
    power = result["group_power"]["Leshy"]
    assert (list(r1) not in panel.get("unmatched", [])) is matched
    assert (panel["status"] != "unmatched") is matched
    assert (list(c6) not in power["unmatched"]) is matched
    assert (power["interval"] is not None) is matched
    if matched:
        assert result["retire_boostagroota"]["margins"], (
            "R2 should reach its margin checks"
        )
        assert not result["retire_boostagroota"].get("blockers"), (
            "R2 should match its resolved underrun"
        )
    else:
        assert not result["decisive"]


def test_leshy_decisions_survive_running_the_remaining_iterations(monkeypatch):
    signal = np.linspace(-2, 2, 256)
    X = pd.DataFrame({"signal": signal, "constant": 0.0})

    def fit():
        learner = lgb.LGBMRegressor(
            n_estimators=16,
            n_jobs=1,
            num_leaves=7,
            max_depth=3,
            min_data_in_leaf=3,
            min_data_in_bin=1,
            verbosity=-1,
            seed=100,
        )
        return Leshy(learner, max_iter=12, perc=90, alpha=0.05, random_state=100).fit(
            X, signal
        )

    stopped = fit()
    fitted_rounds = max(stopped.evidence_["n_resamples"])
    assert fitted_rounds < 12
    assert set(stopped.evidence_["decision"]) == {"confirmed", "rejected"}
    extra = []

    class ContinueAfterResolution:
        def __getattr__(self, name):
            return getattr(np, name)

        def any(self, values, *args, **kwargs):
            found = np.any(values, *args, **kwargs)
            if not found and sys._getframe(1).f_code.co_name == "_select_features":
                extra.append(None)
                return True
            return found

    monkeypatch.setattr(sys.modules[Leshy.__module__], "np", ContinueAfterResolution())
    continued = fit()
    assert len(extra) == 12 - fitted_rounds
    np.testing.assert_array_equal(stopped.get_support(), continued.get_support())
    np.testing.assert_array_equal(
        stopped.selected_features_, continued.selected_features_
    )
    pd.testing.assert_series_equal(
        stopped.evidence_["decision"], continued.evidence_["decision"]
    )


@pytest.mark.parametrize(
    "scenario,rows,resolved", [("clustered", 2400, True), ("null", 400, False)]
)
def test_worker_row_records_why_leshy_stopped(
    selection, monkeypatch, scenario, rows, resolved
):
    _, worker, _ = selection
    rounds = []
    do_tests = Leshy._do_tests

    def observe(self, decisions, hits, iteration):
        result = do_tests(self, decisions, hits, iteration)
        rounds.append(not np.any(decisions == 0))
        return result

    monkeypatch.setattr(Leshy, "_do_tests", observe)
    row = worker(
        {
            "panel": "192",
            "scenario": scenario,
            "task": "regression",
            "seed": 100,
            "method": "Leshy",
            "rows": rows,
        }
    )
    assert row["status"] == "ok"
    assert rounds[-1] is resolved and (len(rounds) < 12) is resolved
    assert row["trees_fitted"] == 16 * len(rounds)
    assert row.get("stopped_resolved") is resolved


def test_report_displays_stop_status_beside_fitted_trees(m02, tmp_path):
    rows = []
    for method, trees, stopped in [("Leshy", 128, True), ("GrootCV", 192, False)]:
        base = next(
            row
            for row in m02["results"]
            if row["seed"] == 100
            and cohort(row) == ("192", "clustered", "regression", method)
        )
        rows.append(dict(base, seed=300, trees_fitted=trees, stopped_resolved=stopped))
    write_m04_results(tmp_path, m02, [300], rows)
    cli("report.py", tmp_path)
    table = [
        re.split(r"\s*\|\s*", line.strip("| "))
        for line in (tmp_path / "summary.md").read_text().lower().splitlines()
        if line.startswith("|")
    ]
    columns = next(
        (
            (tree, stop)
            for header in table
            for tree, label in enumerate(header)
            if re.search(r"\btrees?\b", label)
            for stop in (tree - 1, tree + 1)
            if 0 <= stop < len(header) and re.search(r"resolv|stop", header[stop])
        ),
        None,
    )
    assert columns is not None, (
        "Expected the stop-resolution status beside fitted trees"
    )
    tree, stop = columns
    # Accept a Boolean or the equivalent count/share for a single fit.
    for method, trees, status in [
        ("leshy", 128, r"(?:true|yes|100%|1)(?![\w.%])"),
        ("grootcv", 192, r"(?:false|no|0%|0)(?![\w.%])"),
    ]:
        assert any(
            method in row
            and len(row) > max(columns)
            and re.match(rf"{trees}\b", row[tree])
            and re.match(status, row[stop])
            for row in table
        ), method


def test_selection_cli_offers_m04_profile():
    assert re.search(r"\bm04-decision\b", cli("selection.py", "--help"))


def test_m04_schedule_repeats_m02_r1_r2_and_c6_on_fresh_seeds(
    m02, selection, monkeypatch
):
    cells, _, metadata = selection

    def required(row):
        return (
            row["panel"] in {"96", "192", "defaults"}
            or row["scenario"] == "group_singletons"
            and row["method"] != "GroupedPermutation"
        )

    registered = {cohort(row): row["rows"] for row in m02["results"] if required(row)}
    jobs = cells(PROFILE)
    assert {row["seed"] for row in jobs} == set(SEEDS)
    assert {row["method"] for row in jobs} <= {"Leshy", "GrootCV", "BoostAGroota"}
    assert Counter(
        (cohort(row), row["seed"], row["rows"]) for row in jobs if required(row)
    ) == Counter(
        (key, seed, rows) for key, rows in registered.items() for seed in SEEDS
    )
    check_output = subprocess.check_output

    def fake_git(command, *args, **kwargs):
        if command == ["git", "rev-parse", "HEAD"]:
            return "0" * 40 + "\n"
        return check_output(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", fake_git)
    assert metadata(PROFILE)["seeds"] == list(SEEDS)


@pytest.mark.parametrize(
    "profile,task,scenario",
    [
        ("decision", "regression", "signal"),
        (PROFILE, "regression", "signal"),
        (PROFILE, "classification", "signal"),
        (PROFILE, "poisson", "poisson"),
    ],
)
def test_default_panel_leshy_learner(selection, monkeypatch, profile, task, scenario):
    cells, worker, _ = selection
    jobs = cells(profile)

    def parameters(method):
        call = next(
            row for row in jobs if cohort(row) == ("defaults", scenario, task, method)
        )
        capture = []

        class InspectedFit(BaseException):
            pass

        train = lgb.train

        def observe(*args, **kwargs):
            model = train(*args, **kwargs)
            config = dict(
                re.findall(r"^\[(\w+): (.+)\]$", model.model_to_string(), re.MULTILINE)
            )
            capture.append(config)
            raise InspectedFit

        with monkeypatch.context() as patch:
            patch.setattr(lgb, "train", observe)
            patch.setattr(lgb.sklearn, "train", observe)
            with pytest.raises(InspectedFit):
                worker(dict(call, rows=400))
        return capture[0]

    leshy = parameters("Leshy")
    assert leshy["num_iterations"] == "100"
    if profile == "decision":
        assert tuple(leshy[key] for key in LEARNER_KEYS) == ("7", "3", "3", "1")
    else:
        groot = parameters("GrootCV")
        keys = (*LEARNER_KEYS, "objective", "boosting", "learning_rate", "num_threads")
        assert {key: leshy[key] for key in keys} == {key: groot[key] for key in keys}


@pytest.mark.parametrize(
    "profile,digest",
    [
        (
            "decision",
            "2fa1b26051724888503051e96f7bbc8a59d9de4ca9ec9904cf4d10304b1928c0",
        ),
        ("full", "935db127474454a6965d287f334f400932e723f0bbfb29c03daf416277a3db4c"),
        ("smoke", "595c025e7967025085562549533c929890230e59fe7921b3daa4c46fea319226"),
    ],
)
def test_m02_results_and_regenerated_report_are_frozen(tmp_path, profile, digest):
    reference = M02 / profile
    raw = (reference / "results.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    (tmp_path / "results.json").write_bytes(raw)
    cli("report.py", tmp_path)
    assert (tmp_path / "results.json").read_bytes() == raw

    masks = {
        "summary.md": rb"((?:Report|Evaluator) SHA-256 `)[0-9a-f]{64}(?=`)",
        "decisions.json": rb'("(?:report|evaluator)_sha256": ")[0-9a-f]{64}(?=")',
    }
    for name in masks if profile == "decision" else ("summary.md",):
        expected = (reference / name).read_bytes()
        generated = (tmp_path / name).read_bytes()
        assert re.sub(masks[name], rb"\g<1><hash>", generated) == re.sub(
            masks[name], rb"\g<1><hash>", expected
        )
