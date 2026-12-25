"""Supersession hard-win tests for the resolver."""

from datetime import date

from src.resolver import detect_supersession, resolve
from src.schemas import Chunk, ChunkMetadata, Claim, ConflictPair, RetrievedChunk


def _retrieved(chunk_id, text, doc_date, version="v1", authority=3, title=None):
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            text=text,
            metadata=ChunkMetadata(
                source_id=chunk_id.split("::")[0],
                title=title or chunk_id,
                doc_date=doc_date,
                version=version,
                authority=authority,
            ),
        )
    )


def _conflict(a, b):
    return ConflictPair(
        claim_a=Claim(chunk_id=a, text="Pro costs $79"),
        claim_b=Claim(chunk_id=b, text="Pro costs $99"),
        explanation="different Pro prices",
    )


def test_replaces_year_hard_wins_over_metadata():
    # Newer doc has LOWER authority and would lose on score alone for
    # recency-normalized old doc? Give old doc max authority/version so
    # only the supersession statement can explain the win.
    old = _retrieved(
        "pricing-2025::intro", "Pro plan is $79 per seat.",
        date(2025, 2, 1), version="FY2025", authority=3,
        title="Product Pricing Sheet — FY2025",
    )
    new = _retrieved(
        "pricing-2026::intro",
        "Replaces the FY2025 sheet; grandfathered contracts keep old pricing. "
        "Pro plan is $99 per seat.",
        date(2026, 1, 5), version="FY2026", authority=1,
        title="Product Pricing Sheet — FY2026",
    )
    [res] = resolve(
        [_conflict("pricing-2025::intro", "pricing-2026::intro")],
        [old, new],
        today=date(2026, 7, 26),
    )
    assert res.likely_current_chunk_id == "pricing-2026::intro"
    assert res.confidence == 0.97
    assert "supersedes" in res.rationale
    assert "pricing-2025::intro" in res.rationale  # loser still surfaced


def test_generic_supersedes_all_previous():
    old = _retrieved("hr-v2::pto", "20 days PTO.", date(2025, 1, 15), version="v2")
    new = _retrieved(
        "hr-v3::pto",
        "Supersedes all previous time-off policies. Flexible PTO.",
        date(2026, 4, 1), version="v3",
    )
    assert detect_supersession(new, old) is not None
    assert detect_supersession(old, new) is None


def test_unrelated_replacement_mention_does_not_match():
    a = _retrieved(
        "runbook::deploy", "This replaces the Jenkins pipeline entirely.",
        date(2026, 2, 10), version="v4", authority=2, title="Platform Runbook",
    )
    b = _retrieved(
        "pricing::pro", "Pro is $99.", date(2026, 1, 5),
        version="FY2026", title="Pricing Sheet",
    )
    assert detect_supersession(a, b) is None


def test_same_source_never_supersedes_itself():
    a = _retrieved("hr::a", "Supersedes all previous policies.", date(2026, 1, 1))
    b = _retrieved("hr::b", "Older section.", date(2025, 1, 1))
    assert detect_supersession(a, b) is None
