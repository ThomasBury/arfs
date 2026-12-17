"""Reference cases for the registered shadow-selection comparisons."""

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arfs.feature_selection.allrelevant import _compute_importance


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    return importlib.import_module("selection")


def test_grouped_permutation_uses_weighted_loss_and_does_not_change_input(harness):
    X = pd.DataFrame(
        {"a": [0, 1, 3], "b": [0, 3, 9], "other": [1, 0, 1]}, index=[9, 2, 5]
    )
    original = X.copy()
    target = np.array([0, 5, 15])
    weights = np.array([1.0, 2.0, 4.0])

    class Model:
        def predict(self, frame):
            np.testing.assert_array_equal(frame.b, 3 * frame.a)
            pd.testing.assert_series_equal(frame.other, original.other)
            return 2 * frame.a + frame.b

    class Shuffle:
        def permutation(self, size):
            assert size == len(original)
            return [2, 0, 1]

    model = Model()
    baseline = harness.score_loss("regression", model, X, target, weights)
    shuffled = harness.permutation_loss(
        "regression", model, X, target, weights, ("a", "b"), Shuffle(), 2
    )
    assert shuffled - baseline == pytest.approx((225 + 2 * 25 + 4 * 100) / 7)
    pd.testing.assert_frame_equal(X, original)


def test_group_contributions_cancel_within_output_and_ignore_native_bias():
    X = pd.DataFrame(np.zeros((2, 3)))
    contributions = np.array(
        [[3, -3, 2, 99, -4, 1, -6, 99], [2, 1, 0, 99, 2, -2, 2, 99]]
    )
    scores = _compute_importance(X, contributions, native=True, groups=[(0, 1), (2,)])
    np.testing.assert_array_equal(scores, [(0 + 3 + 3 + 0) / 2, (2 + 6 + 0 + 2) / 2])


def test_paired_statistics_require_exact_seed_coverage_and_normalize_loss(harness):
    decisions = importlib.import_module("decisions")
    rows = []
    for seed, loss, scale in [(100, 4, 2), (101, 9, 3)]:
        common = {
            "seed": seed,
            "panel": "96",
            "scenario": "signal",
            "task": "regression",
            "status": "ok",
            "trees_fitted": 96,
            "all_features_loss": scale,
        }
        rows.extend(
            [
                {**common, "method": "Leshy", "held_out_loss": loss},
                {**common, "method": "GrootCV", "held_out_loss": 2},
            ]
        )
    args = (
        [100, 101],
        [("signal", "regression")],
        ("96", "Leshy"),
        ("96", "GrootCV"),
        96,
    )
    pairs, unmatched = decisions.paired_rows(decisions.collect(rows), *args)
    assert not unmatched
    assert decisions.paired_interval(pairs, "held_out_loss")[0] == pytest.approx(
        (1 + 7 / 3) / 2
    )
    rows[0]["all_features_loss"] = 0
    assert decisions.paired_interval(pairs, "held_out_loss") is None
    pairs, unmatched = decisions.paired_rows(decisions.collect([*rows, rows[1]]), *args)
    assert not pairs
    assert unmatched == [("96", "signal", "regression", "GrootCV")]


def decision_row(
    panel, scenario, task, method, seed, *, trees=None, false_selections=0
):
    return {
        "panel": panel,
        "scenario": scenario,
        "task": task,
        "method": method,
        "seed": seed,
        "status": "ok",
        "trees_fitted": int(panel) if trees is None else trees,
        "false_selections": false_selections,
        "recall": None if scenario == "null" else 1.0,
        "singleton_recall": 1.0,
        "all_features_loss": 1.0,
        "held_out_loss": 1.0,
    }


def test_one_early_exit_makes_the_registered_panel_inconclusive(harness):
    decisions = importlib.import_module("decisions")
    seeds = [100, 101]
    rows = [
        decision_row(
            "96",
            scenario,
            task,
            method,
            seed,
            false_selections=int(method == "GrootCV"),
        )
        for scenario, task in decisions.R1_COHORTS
        for method in decisions.SELECTORS
        for seed in seeds
    ]
    assert (
        decisions.recommendation(decisions.collect(rows), seeds, "96")["winner"]
        == "Leshy"
    )
    first = rows[0]
    first["trees_fitted"] = 64
    outcome = decisions.recommendation(decisions.collect(rows), seeds, "96")
    assert outcome == {
        "status": "unmatched",
        "unmatched": [("96", first["scenario"], first["task"], "Leshy")],
    }


def test_boostagroota_cell_veto_applies_even_when_family_margins_pass(harness):
    decisions = importlib.import_module("decisions")
    seeds = [100, 101]
    rows = [
        decision_row(panel, scenario, task, method, seed)
        for panel in decisions.MATCHED_PANELS
        for family in decisions.FAMILIES.values()
        for scenario, task in family
        for method in (*decisions.SELECTORS, "BoostAGroota")
        for seed in seeds
    ]
    assert decisions.retirement(decisions.collect(rows), seeds, "Leshy")["eligible"]
    for row in rows:
        if (row["panel"], row["scenario"], row["task"]) == (
            "192",
            "signal",
            "regression",
        ) and row["method"] != "BoostAGroota":
            row["false_selections"] = 1
    outcome = decisions.retirement(decisions.collect(rows), seeds, "Leshy")
    assert not outcome["eligible"]
    assert all(row[-1] for row in outcome["margins"])
    assert outcome["blockers"] == [
        "192 / signal / regression / false_selections favored BoostAGroota over both modes"
    ]


def test_unmatched_stress_cohort_blocks_boostagroota_deprecation(harness):
    decisions = importlib.import_module("decisions")
    seeds = [100, 101]
    rows = [
        decision_row(panel, scenario, task, method, seed)
        for panel in decisions.MATCHED_PANELS
        for family in decisions.FAMILIES.values()
        for scenario, task in family
        for method in (*decisions.SELECTORS, "BoostAGroota")
        for seed in seeds
        if (panel, scenario, task, method, seed)
        != ("192", "clustered_noise", "classification", "Leshy", seeds[0])
    ]

    outcome = decisions.retirement(decisions.collect(rows), seeds, "GrootCV")
    assert all(margin[-1] for margin in outcome["margins"])
    assert not outcome["eligible"]
    assert outcome["blockers"] == [
        "Unmatched 192 / clustered_noise / classification / Leshy"
    ]


def test_group_power_requires_complete_tree_matched_pairs(harness):
    decisions = importlib.import_module("decisions")
    seeds = [100, 101]
    rows = [
        decision_row(panel, "group_singletons", task, method, seed, trees=192)
        for panel in ("groups", "group_features")
        for task in ("regression", "classification")
        for method in decisions.SELECTORS
        for seed in seeds
    ]
    rows[0]["trees_fitted"] = 128
    power = decisions.group_power(decisions.collect(rows), seeds)
    assert power["GrootCV"]["interval"] == (0.0, 0.0, 0.0)
    assert power["GrootCV"]["passes"]
    assert power["Leshy"]["interval"] is None
    assert not power["Leshy"]["passes"]


def test_report_distinguishes_benchmark_dependence_from_fit_conditions(
    harness, tmp_path
):
    report = importlib.import_module("report")
    decisions = importlib.import_module("decisions")
    row = decision_row("192", "clustered_noise", "regression", "GrootCV", 100)
    warnings = [
        "row-wise perturbations do not preserve group or time dependence",
        "GrootCV uses custom folds. Row exchangeability is unverified.",
    ]
    row.update(exploratory=warnings, fit_exploratory_reasons=warnings[1:])
    random_split = decision_row("192", "clustered_noise", "regression", "Leshy", 100)
    temporal_split = decision_row("192", "temporal", "regression", "BoostAGroota", 100)
    weighted_fits = [
        decision_row("192", scenario, task, "BoostAGroota", 100)
        for scenario, task in (("weighted", "regression"), ("poisson", "poisson"))
    ]
    payload = {
        "protocol": {"profile": "decision", "git_sha": "test", "seeds": [100]},
        "results": [row, random_split, temporal_split, *weighted_fits],
    }
    text = report.render_decision(tmp_path, payload).read_text()
    assert "| 192 | clustered_noise | regression | GrootCV | 1 | Yes |" in text
    assert f"| Benchmark | {warnings[0]} |" in text
    assert f"| Fit | {warnings[1]} |" in text
    for fit in (random_split, temporal_split):
        cohort = " | ".join(fit[key] for key in ("panel", "scenario", "task", "method"))
        assert f"| {cohort} | 1 | Yes |" in text
        assert f"| {cohort} | Benchmark | random internal validation splits" in text
        assert not fit.get("exploratory")
    for fit in weighted_fits:
        cohort = " | ".join(fit[key] for key in ("panel", "scenario", "task", "method"))
        assert f"| {cohort} | 1 | Yes |" in text
        assert f"| {cohort} | Benchmark | shadow columns shuffle feature values" in text
        assert not fit.get("exploratory")
    assert "**R1 recommendation** Retain GrootCV (inconclusive comparison)." in text
    assert "| Leshy | NA | Inconclusive |" in text
    evaluator_sha = hashlib.sha256(Path(decisions.__file__).read_bytes()).hexdigest()
    result = json.loads((tmp_path / "decisions.json").read_text())
    assert result["evaluator_sha256"] == evaluator_sha
    assert f"Evaluator SHA-256 `{evaluator_sha}`." in text


def test_diagnostics_comparison_checks_values_and_missing_positions(harness):
    diagnostics = importlib.import_module("shadow_diagnostics")
    reference = {
        "versions": {},
        "diagnostics": {"Leshy": {"history": [[0.5, None]], "rank": [1, 2]}},
    }
    for delta, right in ((5e-13, None), (2e-12, None), (0, 0.0)):
        candidate = {
            "versions": {},
            "diagnostics": {
                "Leshy": {"history": [[0.5 + delta, right]], "rank": [1, 2]}
            },
        }
        if delta < 1e-12 and right is None:
            diagnostics.compare(reference, candidate)
        else:
            with pytest.raises(AssertionError, match="Leshy/history"):
                diagnostics.compare(reference, candidate)


def test_group_metrics_count_noise_members_separately_from_false_groups(harness):
    design = harness.data("regression", "group_mixed", 0, rows=100)
    declared = harness.fixed_groups("group_mixed", design.X.columns)
    selected = [*declared["mixed_block"], *declared["noise_block"]]
    assert harness.selection_metrics(selected, design.relevant)["false_selections"] == 4
    assert harness.group_metrics(selected, declared, design.relevant) == {
        "selected_groups": 2,
        "false_groups": 1,
        "singleton_recall": 0.0,
    }


def test_stress_designs_keep_the_declared_dependence_in_their_evaluation_splits(
    harness,
):
    clustered = harness.data("regression", "clustered_noise", 0, rows=600)
    assert clustered.X.groupby(clustered.groups)["x11"].nunique().eq(1).all()
    train, test, _ = harness.split("regression", "clustered_noise", 0, clustered)
    assert set(clustered.groups[train]).isdisjoint(clustered.groups[test])
    temporal = harness.data("regression", "temporal_noise", 0, rows=600)
    assert temporal.X["x11"].autocorr() > 0.5
    train, test, _ = harness.split("regression", "temporal_noise", 0, temporal)
    assert train.max() < test.min()
