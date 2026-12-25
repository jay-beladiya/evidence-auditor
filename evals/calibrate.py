"""Calibration analysis over a completed eval run.

Reads evals/results_raw.jsonl (records need `confidence` and
`verdict_correct`, written by run_evals.py) and prints reliability bins,
expected calibration error, and an abstention-threshold sweep: what
accuracy/coverage tradeoff forcing low-confidence verdicts to abstain
would have produced on this labeled set.

    python evals/calibrate.py                 # results_raw.jsonl
    python evals/calibrate.py path/to.jsonl   # any record file
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration import (
    abstention_threshold_sweep,
    expected_calibration_error,
    recommend_threshold,
    reliability_bins,
)


def load_records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results_raw.jsonl"
    if not path.exists():
        print(f"No records at {path}. Run evals/run_evals.py first.")
        raise SystemExit(1)
    records = load_records(path)
    usable = [r for r in records if r.get("confidence") is not None]
    print(f"{len(usable)}/{len(records)} records carry auditor confidence.")
    if not usable:
        print("Older runs did not record confidence; rerun evals to calibrate.")
        raise SystemExit(1)

    print("\n== Reliability bins (stated confidence vs actual accuracy) ==")
    for b in reliability_bins(usable):
        if b["count"]:
            print(
                f"  [{b['bin_low']:.1f}-{b['bin_high']:.1f}) n={b['count']:3d} "
                f"mean_conf={b['mean_confidence']:.2f} accuracy={b['accuracy']:.2f}"
            )
        else:
            print(f"  [{b['bin_low']:.1f}-{b['bin_high']:.1f}) n=  0")
    print(f"expected calibration error: {expected_calibration_error(usable)}")

    print("\n== Abstention threshold sweep ==")
    print("  thresh coverage accuracy_answered wrong_caught correct_sacrificed")
    for row in abstention_threshold_sweep(usable):
        if row["threshold"] % 0.1 == 0 or row["wrong_caught"]:
            acc = row["accuracy_answered"]
            print(
                f"  {row['threshold']:.2f}   {row['coverage']:.2f}     "
                f"{acc if acc is None else round(acc, 2)}              "
                f"{row['wrong_caught']}            {row['correct_sacrificed']}"
            )
    rec = recommend_threshold(usable, min_coverage=0.8)
    if rec:
        print(
            f"\nRecommended threshold (>=80% coverage): {rec['threshold']:.2f} "
            f"-> accuracy {rec['accuracy_answered']:.2f} at coverage {rec['coverage']:.2f}"
        )


if __name__ == "__main__":
    main()
