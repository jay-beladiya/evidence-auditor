"""Auditor tests with a mocked LLM — no API key, no network."""

import sys
import types
from datetime import date

from src import auditor
from src.schemas import Chunk, ChunkMetadata, RetrievedChunk, VerdictLabel


def _retrieved(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            text=text,
            metadata=ChunkMetadata(
                source_id=chunk_id.split("::")[0],
                title=chunk_id,
                doc_date=date(2026, 1, 1),
                version="v1",
                authority=2,
            ),
        )
    )


def _mock_llm(monkeypatch, payload: dict):
    fake = types.ModuleType("src.llm")
    fake.chat_structured = lambda **kwargs: payload
    monkeypatch.setitem(sys.modules, "src.llm", fake)


def test_multihop_combination_verdict(monkeypatch):
    _mock_llm(
        monkeypatch,
        {
            "label": "sufficient",
            "confidence": 0.85,
            "reasoning": "Guest rule plus corporate SSID rule jointly answer.",
            "supporting_chunk_ids": ["[office-guide::guest-wi-fi]"],
            "combination_chunk_ids": [
                "[office-guide::guest-wi-fi]",
                "security-policy::authentication",
            ],
            "combination_justification": "Office guide: guests use Company-Guest. "
            "Security policy: corporate SSID needs certificate auth.",
            "conflicts": [],
        },
    )
    verdict = auditor.audit(
        "Can a guest join corporate Wi-Fi?",
        [
            _retrieved("office-guide::guest-wi-fi", "Guests use Company-Guest."),
            _retrieved("security-policy::authentication", "Corporate SSID needs certs."),
        ],
    )
    assert verdict.label == VerdictLabel.SUFFICIENT
    # Brackets stripped from every id field, combination included.
    assert verdict.combination_chunk_ids == [
        "office-guide::guest-wi-fi",
        "security-policy::authentication",
    ]
    assert verdict.supporting_chunk_ids == ["office-guide::guest-wi-fi"]
    assert "Company-Guest" in verdict.combination_justification


def test_prompt_teaches_combination_path():
    assert "BY COMBINATION" in auditor.AUDITOR_SYSTEM
    assert "combination_chunk_ids" in auditor.AUDITOR_SYSTEM
    props = auditor.VERDICT_TOOL["parameters"]["properties"]
    assert "combination_chunk_ids" in props
    assert "combination_justification" in props


def test_prompt_teaches_conflict_sensitivity():
    prompt = auditor.AUDITOR_SYSTEM
    # Supersession wording must not cancel a conflict; resolver handles currency.
    assert "Supersession/replacement wording" in prompt
    assert 'does NOT make the verdict' in prompt
    assert "the resolver" in prompt
    # Different values/versions for the same fact conflict even if one is newer.
    assert "even when one chunk is clearly newer" in prompt
    assert "A timeline is still a conflict" in prompt
    # Specificity differences remain non-conflicts.
    assert "Only specificity differences are not conflicts" in prompt
    # Few-shot examples: PTO versions and the supersedes pricing case.
    assert '"15 days"' in prompt and '"20 days"' in prompt
    assert "this replaces the FY2025 sheet" in prompt
    # Tie-break toward flagging.
    assert 'choose "contradictory"' in prompt


def test_nli_mode_dispatch(monkeypatch):
    class FakeNLI:
        def classify(self, premise, hypothesis):
            return {"entailment": 0.1, "neutral": 0.85, "contradiction": 0.05}

    verdict = auditor.audit(
        "How many PTO days?",
        [_retrieved("hr::pto", "Employees get flexible PTO days each year.")],
        mode="nli",
        nli_client=FakeNLI(),
    )
    assert verdict.label == VerdictLabel.SUFFICIENT
