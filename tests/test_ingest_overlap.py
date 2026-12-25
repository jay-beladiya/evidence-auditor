"""Chunk overlap behaviour for oversized sections."""

import itertools

from src.ingest import _overlap_tail, _split_oversized


def test_short_text_unsplit():
    assert _split_oversized("short section") == ["short section"]


def test_oversized_pieces_overlap():
    para_a = "Alpha fact about PTO accrual rules. " * 20
    para_b = "Beta fact about remote work days. " * 20
    para_c = "Gamma fact about parental leave weeks. " * 20
    text = f"{para_a}\n\n{para_b}\n\n{para_c}"
    pieces = _split_oversized(text, overlap=100)
    assert len(pieces) >= 2
    # The start of each later piece repeats the tail of the previous one.
    for prev, nxt in itertools.pairwise(pieces):
        head = nxt[:60]
        assert head[:30] in prev or _overlap_tail(prev, 100)[:30] in nxt


def test_single_huge_paragraph_hard_split_with_overlap():
    text = "word " * 600  # 3000 chars, one paragraph
    pieces = _split_oversized(text, overlap=100)
    assert len(pieces) >= 3
    assert all(len(p) <= 1000 for p in pieces)


def test_overlap_tail_boundaries():
    assert _overlap_tail("short", 100) == ""
    tail = _overlap_tail("First sentence here. Second sentence follows onward.", 30)
    assert tail == "sentence follows onward."  # word-boundary trimmed tail
