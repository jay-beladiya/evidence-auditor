"""Confidence calibration for auditor verdicts.

Pure functions over eval records: each record needs `confidence` (the
auditor's stated confidence in its verdict) and `verdict_correct` (whether
the verdict matched the label). No model calls, no I/O — feed it records
from evals/results_raw.jsonl via evals/calibrate.py.
"""

from __future__ import annotations


def _pairs(records: list[dict]) -> list[tuple[float, bool]]:
    out = []
    for r in records:
        conf = r.get("confidence")
        correct = r.get("verdict_correct")
        if conf is None or correct is None:
            continue
        out.append((min(1.0, max(0.0, float(conf))), bool(correct)))
    return out


def reliability_bins(records: list[dict], n_bins: int = 5) -> list[dict]:
    """Bin verdicts by stated confidence; report mean confidence vs accuracy.

    A calibrated auditor has accuracy ~= mean confidence in every bin.
    Empty bins report count 0 and None rates rather than invented numbers.
    """
    pairs = _pairs(records)
    bins = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        in_bin = [(c, ok) for c, ok in pairs if lo <= c < hi or (i == n_bins - 1 and c == 1.0)]
        bins.append(
            {
                "bin_low": round(lo, 3),
                "bin_high": round(hi, 3),
                "count": len(in_bin),
                "mean_confidence": (
                    round(sum(c for c, _ in in_bin) / len(in_bin), 4) if in_bin else None
                ),
                "accuracy": (
                    round(sum(ok for _, ok in in_bin) / len(in_bin), 4) if in_bin else None
                ),
            }
        )
    return bins


def expected_calibration_error(records: list[dict], n_bins: int = 5) -> float | None:
    """Weighted mean |accuracy - mean confidence| across bins (ECE).

    None when there are no usable records.
    """
    pairs = _pairs(records)
    if not pairs:
        return None
    ece = 0.0
    for b in reliability_bins(records, n_bins):
        if b["count"]:
            ece += (b["count"] / len(pairs)) * abs(b["accuracy"] - b["mean_confidence"])
    return round(ece, 4)


def abstention_threshold_sweep(
    records: list[dict], thresholds: list[float] | None = None
) -> list[dict]:
    """What if verdicts below a confidence threshold were forced to abstain?

    For each threshold: coverage (share answered), accuracy on answered,
    and how many wrong verdicts the threshold would have caught vs how
    many correct ones it would have sacrificed.
    """
    pairs = _pairs(records)
    thresholds = thresholds if thresholds is not None else [i / 20 for i in range(21)]
    rows = []
    for t in thresholds:
        answered = [(c, ok) for c, ok in pairs if c >= t]
        abstained = [(c, ok) for c, ok in pairs if c < t]
        rows.append(
            {
                "threshold": round(t, 3),
                "coverage": round(len(answered) / len(pairs), 4) if pairs else None,
                "accuracy_answered": (
                    round(sum(ok for _, ok in answered) / len(answered), 4)
                    if answered
                    else None
                ),
                "wrong_caught": sum(1 for _, ok in abstained if not ok),
                "correct_sacrificed": sum(1 for _, ok in abstained if ok),
            }
        )
    return rows


def recommend_threshold(records: list[dict], min_coverage: float = 0.8) -> dict | None:
    """Highest-accuracy threshold that keeps at least `min_coverage`.

    Ties break toward the lower threshold (more coverage). None when no
    usable records or no threshold meets the coverage floor.
    """
    rows = [
        r
        for r in abstention_threshold_sweep(records)
        if r["coverage"] is not None and r["coverage"] >= min_coverage
        and r["accuracy_answered"] is not None
    ]
    if not rows:
        return None
    return max(rows, key=lambda r: (r["accuracy_answered"], -r["threshold"]))
