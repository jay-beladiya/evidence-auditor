"""Calibration math on fixture records — synthetic, clearly not live results."""

from src.calibration import (
    abstention_threshold_sweep,
    expected_calibration_error,
    recommend_threshold,
    reliability_bins,
)

# Fixture: confident verdicts mostly right, low-confidence ones mostly wrong.
RECORDS = (
    [{"confidence": 0.95, "verdict_correct": True}] * 8
    + [{"confidence": 0.95, "verdict_correct": False}] * 2
    + [{"confidence": 0.55, "verdict_correct": True}] * 2
    + [{"confidence": 0.55, "verdict_correct": False}] * 3
)


def test_reliability_bins():
    bins = reliability_bins(RECORDS, n_bins=5)
    top = bins[-1]
    assert top["count"] == 10
    assert top["accuracy"] == 0.8
    assert bins[0]["count"] == 0 and bins[0]["accuracy"] is None


def test_ece_none_without_records():
    assert expected_calibration_error([]) is None
    assert expected_calibration_error([{"confidence": None}]) is None


def test_ece_value():
    ece = expected_calibration_error(RECORDS, n_bins=5)
    # 10/15 in top bin |0.8-0.95|=0.15; 5/15 in 0.4-0.6 bin |0.4-0.55|=0.15
    assert ece == 0.15


def test_threshold_sweep_catches_wrong():
    rows = {r["threshold"]: r for r in abstention_threshold_sweep(RECORDS)}
    row = rows[0.6]
    assert row["wrong_caught"] == 3
    assert row["correct_sacrificed"] == 2
    assert row["accuracy_answered"] == 0.8


def test_recommend_threshold_respects_coverage():
    rec = recommend_threshold(RECORDS, min_coverage=0.8)
    assert rec is not None
    assert rec["coverage"] >= 0.8
    assert recommend_threshold([], min_coverage=0.8) is None
