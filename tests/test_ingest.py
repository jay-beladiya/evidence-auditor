"""Tests that need no API key: frontmatter parsing, chunking, corpus integrity."""

from datetime import date

from src.ingest import load_corpus, parse_frontmatter


def test_parse_frontmatter():
    meta, body = parse_frontmatter(
        '---\nsource_id: x\ntitle: "T"\ndoc_date: 2026-01-01\nauthority: 3\n---\n\n# Hello'
    )
    assert meta["source_id"] == "x"
    assert meta["title"] == "T"
    assert meta["authority"] == "3"
    assert body.startswith("# Hello")


def test_corpus_loads_with_metadata():
    chunks = load_corpus()
    assert len(chunks) >= 30, "expected ~40+ section chunks from 11 docs"
    for c in chunks:
        assert c.chunk_id
        assert c.text
        assert isinstance(c.metadata.doc_date, date)
        assert 1 <= c.metadata.authority <= 3


def test_conflicting_docs_present():
    sources = {c.metadata.source_id for c in load_corpus()}
    assert {"hr-policy-v1", "hr-policy-v2", "hr-policy-v3"} <= sources
    assert {"runbook-current", "runbook-stale-copy"} <= sources
    assert {"pricing-2025", "pricing-2026"} <= sources


def test_chunk_ids_unique():
    ids = [c.chunk_id for c in load_corpus()]
    assert len(ids) == len(set(ids))
