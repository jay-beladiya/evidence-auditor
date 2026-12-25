"""Corpus ingestion: parse frontmatter, chunk by section, attach metadata.

Chunking strategy: split on `##` section headings (policies are naturally
sectioned), then split any oversized section on paragraph boundaries. Every
chunk carries the document's date/version/authority metadata — the conflict
resolver depends on it.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from .config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS, CORPUS_DIR
from .schemas import Chunk, ChunkMetadata


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse a flat YAML frontmatter block without a yaml dependency."""
    if not text.startswith("---"):
        return {}, text
    _, fm, body = text.split("---", 2)
    meta: dict = {}
    for line in fm.strip().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, body.strip()


def _split_sections(body: str) -> list[tuple[str | None, str]]:
    """Split markdown body into (section_heading, section_text) pairs."""
    sections: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line.removeprefix("## ").strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return [(h, t) for h, t in sections if t]


def _overlap_tail(text: str, overlap: int = CHUNK_OVERLAP_CHARS) -> str:
    """Last ~overlap chars of text, trimmed to a sentence/word boundary.

    Prepended to the next chunk so a fact split across a chunk boundary
    still appears whole in at least one chunk.
    """
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    # Prefer starting at a sentence boundary, else a word boundary.
    for sep in (". ", "\n", " "):
        idx = tail.find(sep)
        if 0 <= idx < len(tail) - 20:
            return tail[idx + len(sep):].strip()
    return tail.strip()


def _split_oversized(text: str, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Split a section on paragraph boundaries if it exceeds CHUNK_MAX_CHARS.

    Consecutive pieces share an overlap tail (CHUNK_OVERLAP_CHARS) so
    boundary-spanning facts remain retrievable.
    """
    if len(text) <= CHUNK_MAX_CHARS:
        return [text]
    parts: list[str] = []
    buf = ""
    for para in text.split("\n\n"):
        # A single paragraph longer than the cap: hard-split with overlap.
        while len(para) > CHUNK_MAX_CHARS:
            head, para = para[:CHUNK_MAX_CHARS], para[CHUNK_MAX_CHARS - overlap:]
            parts.append(head.strip())
        if buf and len(buf) + len(para) + 2 > CHUNK_MAX_CHARS:
            parts.append(buf.strip())
            tail = _overlap_tail(buf, overlap)
            buf = f"{tail}\n\n{para}" if tail else para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf.strip():
        parts.append(buf.strip())
    return parts


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Chunk]:
    """Load all corpus documents and return section-level chunks."""
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        meta_raw, body = parse_frontmatter(path.read_text(encoding="utf-8"))
        base_meta = dict(
            source_id=meta_raw.get("source_id", path.stem),
            title=meta_raw.get("title", path.stem),
            doc_date=date.fromisoformat(meta_raw["doc_date"]),
            version=meta_raw.get("version"),
            authority=int(meta_raw.get("authority", 1)),
        )
        for heading, section_text in _split_sections(body):
            for i, piece in enumerate(_split_oversized(section_text)):
                suffix = f"-{i}" if i else ""
                slug = (heading or "intro").lower().replace(" ", "-").replace("&", "and")
                chunks.append(
                    Chunk(
                        chunk_id=f"{base_meta['source_id']}::{slug}{suffix}",
                        text=piece,
                        metadata=ChunkMetadata(**base_meta, section=heading),
                    )
                )
    return chunks


if __name__ == "__main__":
    for c in load_corpus():
        print(f"{c.chunk_id}  ({len(c.text)} chars, {c.metadata.doc_date})")
