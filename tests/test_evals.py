"""Eval set integrity + retrieval recall metric. No API key."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

from run_evals import load_questions, retrieval_recall_at_k

from src.ingest import load_corpus


def test_eval_set_size_and_categories():
    questions = load_questions()
    assert len(questions) >= 60
    counts = Counter(q["category"] for q in questions)
    for category in ("clean", "conflicting", "unanswerable", "multi-hop"):
        assert counts[category] >= 10, counts
    assert len({q["id"] for q in questions}) == len(questions)


def test_eval_sources_exist_in_corpus():
    sources = {c.metadata.source_id for c in load_corpus()}
    for q in load_questions():
        for source in q["relevant_sources"]:
            assert source in sources, (q["id"], source)
        gold = q.get("gold_current_source")
        if gold:
            assert gold in sources, (q["id"], gold)
            assert gold in q["relevant_sources"]


def test_eval_verdict_labels_consistent():
    for q in load_questions():
        if q["category"] == "conflicting":
            assert q["expected_verdict"] == "contradictory"
            assert q["gold_current_source"]
        if q["category"] == "unanswerable":
            assert q["expected_verdict"] == "insufficient"
            assert q["relevant_sources"] == []


def test_retrieval_recall_at_k():
    assert retrieval_recall_at_k(["a", "b"], ["a", "x", "b"]) == 1.0
    assert retrieval_recall_at_k(["a", "b"], ["a", "x"]) == 0.5
    assert retrieval_recall_at_k(["a"], ["x"]) == 0.0
    assert retrieval_recall_at_k([], ["x"]) is None


def test_questions_file_is_valid_jsonl():
    path = Path(__file__).resolve().parent.parent / "evals" / "questions.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            json.loads(line)
