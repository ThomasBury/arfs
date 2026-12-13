"""Reference cases for the registered shadow-selection comparisons."""

import importlib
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
