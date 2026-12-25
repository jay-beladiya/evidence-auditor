"""NLI auditor tests with a mock entailment client — no model download."""

from datetime import date

from src.nli import audit_with_nli, extract_candidate_claims, find_contradictions
from src.schemas import Chunk, ChunkMetadata, Claim, RetrievedChunk, VerdictLabel


def _retrieved(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            text=text,
            metadata=ChunkMetadata(
                source_id=chunk_id.split("::")[0],
                title=chunk_id,
                doc_date=date(2026, 1, 1),
                authority=2,
            ),
        )
    )


class KeywordNLI:
    """Contradiction when both texts mention PTO with different day counts."""

    def classify(self, premise, hypothesis):
        import re

        a = set(re.findall(r"\d+", premise))
        b = set(re.findall(r"\d+", hypothesis))
        if a and b and a != b:
            return {"entailment": 0.02, "neutral": 0.08, "contradiction": 0.9}
        return {"entailment": 0.2, "neutral": 0.75, "contradiction": 0.05}


def test_contradiction_detected_across_chunks():
    claims = [
        Claim(chunk_id="hr-v1::pto", text="Employees get 15 PTO days per year."),
        Claim(chunk_id="hr-v2::pto", text="Employees get 20 PTO days per year."),
    ]
    conflicts = find_contradictions(claims, KeywordNLI())
    assert len(conflicts) == 1
    assert "0.90" in conflicts[0].explanation


def test_same_chunk_claims_not_compared():
    claims = [
        Claim(chunk_id="hr::pto", text="Employees get 15 PTO days."),
        Claim(chunk_id="hr::pto", text="Contractors get 20 PTO days."),
    ]
    assert find_contradictions(claims, KeywordNLI()) == []


def test_audit_with_nli_contradictory():
    verdict = audit_with_nli(
        "How many PTO days do employees get?",
        [
            _retrieved("hr-v1::pto", "Employees get 15 PTO days per year."),
            _retrieved("hr-v2::pto", "Employees get 20 PTO days per year."),
        ],
        client=KeywordNLI(),
    )
    assert verdict.label == VerdictLabel.CONTRADICTORY
    assert verdict.conflicts


def test_audit_with_nli_insufficient_when_no_relevant_claims():
    verdict = audit_with_nli(
        "What is the sabbatical policy?",
        [_retrieved("hr::pto", "Employees get flexible PTO days per year.")],
        client=KeywordNLI(),
    )
    assert verdict.label == VerdictLabel.INSUFFICIENT


def test_extract_candidate_claims_filters_by_query_words():
    claims = extract_candidate_claims(
        "How many PTO days?",
        [_retrieved("hr::pto", "Employees get 15 PTO days. The office has parking.")],
    )
    assert len(claims) == 1
    assert "PTO" in claims[0].text
