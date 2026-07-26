"""Resolver heuristic tests — deterministic, no API key needed."""

from datetime import date

from src.resolver import resolve
from src.schemas import (
    Chunk,
    ChunkMetadata,
    Claim,
    ConflictPair,
    RetrievedChunk,
)


def _retrieved(chunk_id: str, doc_date: date, version: str, authority: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            text="text",
            metadata=ChunkMetadata(
                source_id=chunk_id.split("::")[0],
                title=chunk_id,
                doc_date=doc_date,
                version=version,
                authority=authority,
            ),
        )
    )


def _conflict(id_a: str, id_b: str) -> ConflictPair:
    return ConflictPair(
        claim_a=Claim(chunk_id=id_a, text="PTO is 15 days"),
        claim_b=Claim(chunk_id=id_b, text="PTO is 20 days"),
        explanation="different PTO allowances",
    )


def test_newer_doc_wins():
    retrieved = [
        _retrieved("old::pto", date(2023, 3, 1), "v1", 3),
        _retrieved("new::pto", date(2026, 4, 1), "v3", 3),
    ]
    [res] = resolve([_conflict("old::pto", "new::pto")], retrieved, today=date(2026, 7, 26))
    assert res.likely_current_chunk_id == "new::pto"
    assert res.confidence > 0.5
    assert "2026" in res.rationale


def test_authority_breaks_near_ties():
    # Stale informal copy vs slightly newer official doc: official + newer wins.
    retrieved = [
        _retrieved("wiki::deploy", date(2024, 6, 20), "v2", 1),
        _retrieved("official::deploy", date(2026, 2, 10), "v4", 2),
    ]
    [res] = resolve([_conflict("wiki::deploy", "official::deploy")], retrieved,
                    today=date(2026, 7, 26))
    assert res.likely_current_chunk_id == "official::deploy"


def test_both_sources_always_surfaced():
    retrieved = [
        _retrieved("a::x", date(2025, 1, 1), "v1", 2),
        _retrieved("b::x", date(2026, 1, 1), "v2", 2),
    ]
    [res] = resolve([_conflict("a::x", "b::x")], retrieved, today=date(2026, 7, 26))
    # The losing source must remain visible in the resolution rationale.
    assert "a::x" in res.rationale and "b::x" in res.rationale
