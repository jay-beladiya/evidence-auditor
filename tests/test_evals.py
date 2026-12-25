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
        if q["expected_verdict"] == "contradictory":
            # Currency resolution is scored against a gold current source,
            # including multi-hop scenarios whose retrieval surfaces old and
            # current versions of the same fact (multihop-08/09/11/13).
            assert q["gold_current_source"]
            assert len(q["relevant_sources"]) >= 2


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


def test_run_audited_records_each_question(tmp_path, monkeypatch):
    """Regression: recall summary block once broke the per-question loop,
    leaving records empty and crashing summarize with IndexError."""
    import types
    from types import SimpleNamespace

    import run_evals
    from src.schemas import VerdictLabel

    chunk = SimpleNamespace(
        chunk_id="doc-a::0",
        metadata=SimpleNamespace(source_id="doc-a"),
    )
    retrieved = [SimpleNamespace(chunk=chunk)]

    fake_retrieve = types.ModuleType("src.retrieve")
    fake_retrieve.HybridRetriever = lambda: SimpleNamespace(
        search=lambda q: retrieved
    )
    fake_auditor = types.ModuleType("src.auditor")
    fake_auditor.audit = lambda q, r: SimpleNamespace(
        label=VerdictLabel.SUFFICIENT, confidence=0.9, conflicts=[]
    )
    fake_generate = types.ModuleType("src.generate")
    fake_generate.generate_gated = lambda q, r, v, res: SimpleNamespace(
        abstained=False, answer="answer"
    )
    fake_resolver = types.ModuleType("src.resolver")
    fake_resolver.resolve = lambda conflicts, r: []
    for name, mod in [
        ("src.retrieve", fake_retrieve),
        ("src.auditor", fake_auditor),
        ("src.generate", fake_generate),
        ("src.resolver", fake_resolver),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    questions = [
        {"id": "q1", "category": "clean", "question": "one?",
         "expected_verdict": "sufficient", "relevant_sources": ["doc-a"]},
        {"id": "q2", "category": "clean", "question": "two?",
         "expected_verdict": "sufficient", "relevant_sources": ["doc-a"]},
    ]
    results = tmp_path / "results.jsonl"
    records = run_evals.run_audited(questions, results)
    assert [r["id"] for r in records] == ["q1", "q2"]
    assert all(r["verdict_correct"] for r in records)
    lines = results.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    run_evals.summarize(records)  # must not crash


def test_summarize_empty_records(capsys):
    import run_evals

    run_evals.summarize([])
    assert "No records" in capsys.readouterr().out
