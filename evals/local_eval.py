"""No-API-key local eval: retrieval, reranker, NLI auditor, calibration.

Runs everything that does not need an LLM key, using the ONNX backend
(src/onnx_models.py, `pip install 'evidence-auditor[onnx]'`):

1. Retrieval recall@k + MRR (hybrid dense+BM25) on evals/questions.jsonl
2. Same with the cross-encoder reranker enabled (before/after)
3. NLI auditor verdicts (DeBERTa) vs labels: verdict accuracy,
   contradiction precision/recall, abstention, latency per question
4. Calibration (ECE, reliability bins, threshold) over the NLI records

The LLM auditor/generator eval still needs a provider key:
    export GEMINI_API_KEY=<your key>   # free tier: aistudio.google.com
    python evals/run_evals.py
    python evals/calibrate.py

Usage:
    python evals/local_eval.py            # full local run
    python evals/local_eval.py --no-nli   # retrieval + reranker only
Writes evals/results_local.json (raw records + summary).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.run_evals import load_questions, retrieval_recall_at_k
from src.calibration import (
    expected_calibration_error,
    recommend_threshold,
    reliability_bins,
)
from src.ingest import load_corpus
from src.nli import audit_with_nli
from src.onnx_models import OnnxEmbedder, OnnxNLI, OnnxReranker
from src.retrieve import HybridRetriever
from src.schemas import VerdictLabel


class _QueryEmbedder:
    """HybridRetriever calls _get_model().encode([q], normalize_embeddings=True)."""

    def __init__(self, embedder: OnnxEmbedder):
        self._embedder = embedder

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        return self._embedder.encode(list(texts))


def _retrieval_metrics(retriever, questions, top_k=6):
    recalls, reciprocal_ranks, misses = [], [], []
    for q in questions:
        retrieved = retriever.search(q["question"], top_k=top_k)
        sources = [r.chunk.metadata.source_id for r in retrieved]
        recall = retrieval_recall_at_k(q.get("relevant_sources") or [], sources)
        if recall is None:
            continue
        recalls.append(recall)
        gold = set(q["relevant_sources"])
        rr = 0.0
        for rank, source in enumerate(sources, start=1):
            if source in gold:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
        if recall < 1.0:
            misses.append({"id": q["id"], "recall": recall, "retrieved": sources})
    return {
        "questions_scored": len(recalls),
        "mean_recall_at_k": round(statistics.mean(recalls), 4) if recalls else None,
        "full_hit_rate": (
            round(sum(1 for r in recalls if r == 1.0) / len(recalls), 4) if recalls else None
        ),
        "mrr": round(statistics.mean(reciprocal_ranks), 4) if reciprocal_ranks else None,
        "misses": misses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-nli", action="store_true", help="skip the NLI auditor run")
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    questions = load_questions()
    chunks = load_corpus()
    print(f"{len(questions)} questions, {len(chunks)} chunks")

    embedder = OnnxEmbedder()
    embeddings = embedder.encode([c.text for c in chunks])

    base = HybridRetriever(chunks=chunks, embeddings=embeddings)
    base._model = _QueryEmbedder(embedder)
    retrieval = _retrieval_metrics(base, questions, args.top_k)
    print("retrieval (hybrid):", {k: v for k, v in retrieval.items() if k != "misses"})

    reranked = HybridRetriever(
        chunks=chunks, embeddings=embeddings, reranker=OnnxReranker()
    )
    reranked._model = _QueryEmbedder(embedder)
    retrieval_reranked = _retrieval_metrics(reranked, questions, args.top_k)
    print(
        "retrieval (reranked):",
        {k: v for k, v in retrieval_reranked.items() if k != "misses"},
    )

    summary = {"retrieval": retrieval, "retrieval_reranked": retrieval_reranked}
    records = []

    if not args.no_nli:
        nli = OnnxNLI()
        latencies = []
        for q in questions:
            retrieved = base.search(q["question"], top_k=args.top_k)
            start = time.perf_counter()
            verdict = audit_with_nli(q["question"], retrieved, client=nli)
            latencies.append(time.perf_counter() - start)
            records.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "expected_verdict": q["expected_verdict"],
                    "verdict": verdict.label.value,
                    "verdict_correct": verdict.label.value == q["expected_verdict"],
                    "confidence": verdict.confidence,
                    "conflicts_found": len(verdict.conflicts),
                }
            )
        correct = sum(r["verdict_correct"] for r in records)
        by_category = defaultdict(lambda: [0, 0])
        for r in records:
            by_category[r["category"]][1] += 1
            by_category[r["category"]][0] += r["verdict_correct"]
        flagged = [r for r in records if r["verdict"] == VerdictLabel.CONTRADICTORY.value]
        true_conflicts = [r for r in records if r["expected_verdict"] == "contradictory"]
        tp = sum(1 for r in flagged if r["expected_verdict"] == "contradictory")
        unanswerable = [r for r in records if r["expected_verdict"] == "insufficient"]
        answerable = [r for r in records if r["expected_verdict"] != "insufficient"]
        summary["nli"] = {
            "verdict_accuracy": round(correct / len(records), 4),
            "correct": correct,
            "total": len(records),
            "by_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_category.items())},
            "contradiction_precision": round(tp / len(flagged), 4) if flagged else None,
            "contradiction_recall": (
                round(tp / len(true_conflicts), 4) if true_conflicts else None
            ),
            "abstention_on_unanswerable": (
                f"{sum(1 for r in unanswerable if r['verdict'] == 'insufficient')}"
                f"/{len(unanswerable)}"
            ),
            "over_abstention": (
                f"{sum(1 for r in answerable if r['verdict'] == 'insufficient')}"
                f"/{len(answerable)}"
            ),
            "latency_s_median": round(statistics.median(latencies), 3),
            "latency_s_mean": round(statistics.mean(latencies), 3),
        }
        print("nli:", summary["nli"])
        summary["calibration_nli"] = {
            "ece": expected_calibration_error(records),
            "reliability_bins": reliability_bins(records),
            "recommended_threshold": recommend_threshold(records),
            "note": "NLI confidences are fixed per verdict type (0.6/0.65/0.75), "
            "so calibration here measures those constants, not a learned score.",
        }
        print("calibration (nli records): ece =", summary["calibration_nli"]["ece"])

    out = Path(__file__).parent / "results_local.json"
    out.write_text(
        json.dumps({"summary": summary, "nli_records": records}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
