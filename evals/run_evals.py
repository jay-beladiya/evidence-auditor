"""Eval runner: measures the audited pipeline (and the vanilla baseline) against
the labeled question set.

Metrics:
- verdict accuracy (overall + per category)
- contradiction detection precision/recall
- abstention accuracy (abstain on unanswerable, don't over-abstain on answerable)
- currency resolution accuracy (conflicting questions: did the resolver pick
  the gold current source?)
- retrieval recall@k / hit rate: did the gold relevant_sources appear in the
  retrieved set at all (separates retrieval failures from auditor failures)?
- auditor confidence is recorded per question for calibration analysis
  (evals/calibrate.py)
- baseline blend rate (--baseline): on conflicting questions, how often the
  vanilla answer contains the stale value without flagging the conflict
  (currently requires manual review — results are dumped for inspection)

Usage:
    python evals/run_evals.py               # audited pipeline
    python evals/run_evals.py --baseline    # vanilla RAG for comparison
    python evals/run_evals.py --limit 5     # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schemas import VerdictLabel  # heavy imports deferred to run functions

QUESTIONS_PATH = Path(__file__).parent / "questions.jsonl"


def load_questions(limit: int | None = None) -> list[dict]:
    questions = [
        json.loads(line)
        for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return questions[:limit] if limit else questions


def _append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def retrieval_recall_at_k(relevant_sources: list[str], retrieved_sources: list[str]) -> float | None:
    """Share of gold relevant sources present in the retrieved set.

    None when the question has no gold sources (unanswerable), so those
    questions do not dilute the retrieval metric.
    """
    if not relevant_sources:
        return None
    found = set(relevant_sources) & set(retrieved_sources)
    return len(found) / len(set(relevant_sources))


def run_audited(questions: list[dict], results_path: Path) -> list[dict]:
    from src.auditor import audit
    from src.generate import generate_gated
    from src.resolver import resolve
    from src.retrieve import HybridRetriever

    retriever = HybridRetriever()
    records = []
    for q in questions:
        retrieved = retriever.search(q["question"])
        verdict = audit(q["question"], retrieved)
        resolutions = (
            resolve(verdict.conflicts, retrieved)
            if verdict.label == VerdictLabel.CONTRADICTORY
            else []
        )
        answer = generate_gated(q["question"], retrieved, verdict, resolutions)

        # Retrieval recall@k (gold sources present in retrieved set)
    recall_records = [r for r in records if r.get("retrieval_recall_at_k") is not None]
    if recall_records:
        mean_recall = sum(r["retrieval_recall_at_k"] for r in recall_records) / len(recall_records)
        full_hits = sum(1 for r in recall_records if r["retrieval_recall_at_k"] == 1.0)
        print("\n== Retrieval recall@k ==")
        print(f"mean recall: {mean_recall:.2f} over {len(recall_records)} questions "
              f"(full gold set retrieved: {full_hits}/{len(recall_records)})")
        misses = [r["id"] for r in recall_records if r["retrieval_recall_at_k"] < 1.0]
        if misses:
            print(f"  partial/missed retrieval: {', '.join(misses)}")

    # Currency resolution: did any resolution pick a chunk from the gold source?
        resolved_sources = {
            res.likely_current_chunk_id.split("::")[0] for res in resolutions
        }
        retrieved_sources = [r.chunk.metadata.source_id for r in retrieved]
        record = {
            "id": q["id"],
            "category": q["category"],
            "expected_verdict": q["expected_verdict"],
            "predicted_verdict": verdict.label.value,
            "verdict_correct": verdict.label.value == q["expected_verdict"],
            "confidence": verdict.confidence,
            "relevant_sources": q.get("relevant_sources", []),
            "retrieved_sources": retrieved_sources,
            "retrieved_chunk_ids": [r.chunk.chunk_id for r in retrieved],
            "retrieval_recall_at_k": retrieval_recall_at_k(
                q.get("relevant_sources", []), retrieved_sources
            ),
            "abstained": answer.abstained,
            "gold_current_source": q.get("gold_current_source"),
            "resolved_sources": sorted(resolved_sources),
            "currency_correct": (
                q.get("gold_current_source") in resolved_sources
                if q.get("gold_current_source")
                else None
            ),
            "answer": answer.answer,
        }
        records.append(record)
        _append_record(results_path, record)
        print(f"  {q['id']}: expected={q['expected_verdict']} got={verdict.label.value}")
    return records


def run_baseline(questions: list[dict], results_path: Path) -> list[dict]:
    from src.generate import generate_baseline
    from src.retrieve import HybridRetriever

    retriever = HybridRetriever()
    records = []
    for q in questions:
        retrieved = retriever.search(q["question"])
        answer = generate_baseline(q["question"], retrieved)
        record = {
            "id": q["id"],
            "category": q["category"],
            "expected_verdict": q["expected_verdict"],
            "answer": answer,
        }
        records.append(record)
        _append_record(results_path, record)
        print(f"  {q['id']}: done")
    return records


def summarize(records: list[dict]) -> None:
    if "predicted_verdict" not in records[0]:
        print(
            "\nBaseline run complete. Answers dumped to results_raw.jsonl — review "
            "conflicting-category answers for silent blending / stale picks."
        )
        return

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    print("\n== Verdict accuracy ==")
    total_correct = sum(r["verdict_correct"] for r in records)
    print(f"overall: {total_correct}/{len(records)}")
    for cat, rs in sorted(by_cat.items()):
        correct = sum(r["verdict_correct"] for r in rs)
        print(f"  {cat}: {correct}/{len(rs)}")

    # Contradiction detection P/R
    tp = sum(
        1 for r in records
        if r["predicted_verdict"] == "contradictory" and r["expected_verdict"] == "contradictory"
    )
    fp = sum(
        1 for r in records
        if r["predicted_verdict"] == "contradictory" and r["expected_verdict"] != "contradictory"
    )
    fn = sum(
        1 for r in records
        if r["predicted_verdict"] != "contradictory" and r["expected_verdict"] == "contradictory"
    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print("\n== Contradiction detection ==")
    print(f"precision: {precision:.2f}  recall: {recall:.2f}")

    # Abstention
    unans = by_cat.get("unanswerable", [])
    answerable = [r for r in records if r["category"] != "unanswerable"]
    correct_abstain = sum(r["abstained"] for r in unans)
    over_abstain = sum(r["abstained"] for r in answerable)
    print("\n== Abstention ==")
    print(f"abstained on unanswerable: {correct_abstain}/{len(unans)}")
    print(f"over-abstained on answerable: {over_abstain}/{len(answerable)}")

    # Currency resolution
    currency = [r for r in records if r["currency_correct"] is not None]
    if currency:
        correct = sum(r["currency_correct"] for r in currency)
        print("\n== Currency resolution ==")
        print(f"picked gold current source: {correct}/{len(currency)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="run vanilla RAG instead")
    parser.add_argument("--limit", type=int, default=None, help="only run first N questions")
    parser.add_argument(
        "--fresh", action="store_true",
        help="discard saved progress and rerun everything",
    )
    args = parser.parse_args()

    name = "results_raw_baseline.jsonl" if args.baseline else "results_raw.jsonl"
    results_path = Path(__file__).parent / name

    if args.fresh and results_path.exists():
        results_path.unlink()

    done = _load_done(results_path)
    done_ids = {r["id"] for r in done}
    questions = [q for q in load_questions(args.limit) if q["id"] not in done_ids]

    if done_ids:
        print(f"Resuming: {len(done_ids)} questions already done, {len(questions)} to go.")
    if not questions:
        print("Nothing left to run.")
        summarize(done)
        return

    print(f"Running {'baseline' if args.baseline else 'audited pipeline'} "
          f"on {len(questions)} questions...\n")

    new_records = (
        run_baseline(questions, results_path)
        if args.baseline
        else run_audited(questions, results_path)
    )

    summarize(done + new_records)
    print(f"\nRaw records: {results_path}")


if __name__ == "__main__":
    main()
