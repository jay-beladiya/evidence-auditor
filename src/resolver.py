"""Conflict resolver: given contradictory claims, rank which source is likely
current — and explain why. It NEVER silently picks a winner; the generator is
required to surface both sources.

v0 is a deterministic, metadata-grounded heuristic (that's a feature: the
rationale is auditable). Scoring per conflicting chunk:

    recency   — newer doc_date wins (dominant signal)
    version   — higher version label wins when comparable (v3 > v2 > v1)
    authority — official policy (3) > team doc (2) > informal copy (1)

Supersession: a doc that literally says it "supersedes/replaces" the other
source (matched by year, version, title words, or a generic "all previous"
while being newer) hard-wins regardless of the metadata score.

TODO(v2): LLM tie-breaker for cases metadata can't separate (same date,
          same authority), e.g. reasoning over which text reads as current.
"""

from __future__ import annotations

import re
from datetime import date

from .schemas import ConflictPair, Resolution, RetrievedChunk

_VERSION_RE = re.compile(r"v?(\d+)", re.IGNORECASE)

# Heuristic weights — recency dominates, authority breaks ties, version helps
# when dates are missing/equal.
W_RECENCY = 0.6
W_VERSION = 0.2
W_AUTHORITY = 0.2


def _version_number(version: str | None) -> int | None:
    if not version:
        return None
    m = _VERSION_RE.search(version)
    return int(m.group(1)) if m else None


def _score(chunk_id: str, retrieved: list[RetrievedChunk], today: date) -> tuple[float, list[str]]:
    r = next((r for r in retrieved if r.chunk.chunk_id == chunk_id), None)
    if r is None:
        return 0.0, [f"chunk {chunk_id} not found in retrieved set"]

    m = r.chunk.metadata
    notes: list[str] = []

    # Recency: normalize age to [0, 1] over a 5-year window.
    age_days = (today - m.doc_date).days
    recency = max(0.0, 1.0 - age_days / (5 * 365))
    notes.append(f"dated {m.doc_date}")

    version_num = _version_number(m.version)
    version = min(1.0, (version_num or 0) / 5.0)
    if m.version:
        notes.append(f"version {m.version}")

    authority = m.authority / 3.0
    notes.append(f"authority {m.authority}/3")

    return W_RECENCY * recency + W_VERSION * version + W_AUTHORITY * authority, notes


_SUPERSEDES_RE = re.compile(
    r"\b(supersedes|superseding|replaces|replacing|replaced)\b([^.\n]*)",
    re.IGNORECASE,
)
_GENERIC_SUPERSESSION = (
    "all previous", "previous", "prior", "earlier", "old", "existing",
)


def _find(chunk_id: str, retrieved: list[RetrievedChunk]) -> RetrievedChunk | None:
    return next((r for r in retrieved if r.chunk.chunk_id == chunk_id), None)


def detect_supersession(
    winner: RetrievedChunk, loser: RetrievedChunk
) -> str | None:
    """Return the supersession statement if `winner`'s text explicitly
    supersedes/replaces `loser`, else None.

    A statement matches the loser when it mentions the loser's year,
    version label, or a distinctive title word, or when it generically
    supersedes "all previous ..." documents and the winner is newer.
    """
    wm, lm = winner.chunk.metadata, loser.chunk.metadata
    if wm.source_id == lm.source_id:
        return None
    title_words = {
        w for w in re.findall(r"[a-z]{4,}", lm.title.lower())
        if w not in {x for x in re.findall(r"[a-z]{4,}", wm.title.lower())}
    }
    for verb, tail in _SUPERSEDES_RE.findall(winner.chunk.text):
        tail_low = tail.lower()
        mentions_loser = (
            str(lm.doc_date.year) in tail
            or (lm.version and lm.version.lower() in tail_low)
            or any(w in tail_low for w in title_words)
            or lm.source_id.replace("-", " ") in tail_low
        )
        generic = any(g in tail_low for g in _GENERIC_SUPERSESSION)
        if mentions_loser or (generic and wm.doc_date > lm.doc_date):
            return f"{verb}{tail}".strip()
    return None


def resolve(
    conflicts: list[ConflictPair],
    retrieved: list[RetrievedChunk],
    today: date | None = None,
) -> list[Resolution]:
    """Rank each conflict pair's sources by likely currency."""
    today = today or date.today()
    resolutions: list[Resolution] = []

    for conflict in conflicts:
        score_a, notes_a = _score(conflict.claim_a.chunk_id, retrieved, today)
        score_b, notes_b = _score(conflict.claim_b.chunk_id, retrieved, today)

        # Supersession hard-win: explicit "supersedes/replaces X" beats scores.
        ra = _find(conflict.claim_a.chunk_id, retrieved)
        rb = _find(conflict.claim_b.chunk_id, retrieved)
        sup_a = detect_supersession(ra, rb) if ra and rb else None
        sup_b = detect_supersession(rb, ra) if ra and rb else None
        if bool(sup_a) != bool(sup_b):
            winner_r, loser_r, statement = (
                (ra, rb, sup_a) if sup_a else (rb, ra, sup_b)
            )
            resolutions.append(
                Resolution(
                    conflict=conflict,
                    likely_current_chunk_id=winner_r.chunk.chunk_id,
                    rationale=(
                        f"[{winner_r.chunk.chunk_id}] explicitly supersedes "
                        f"[{loser_r.chunk.chunk_id}]: \"{statement}\" "
                        f"({winner_r.chunk.metadata.doc_date} vs "
                        f"{loser_r.chunk.metadata.doc_date})"
                    ),
                    confidence=0.97,
                )
            )
            continue

        if score_a >= score_b:
            winner, w_notes, loser, l_notes = (
                conflict.claim_a.chunk_id, notes_a, conflict.claim_b.chunk_id, notes_b,
            )
            margin = score_a - score_b
        else:
            winner, w_notes, loser, l_notes = (
                conflict.claim_b.chunk_id, notes_b, conflict.claim_a.chunk_id, notes_a,
            )
            margin = score_b - score_a

        # Confidence: 0.5 (coin flip) up to ~0.95 for large metadata margins.
        confidence = min(0.95, 0.5 + margin)

        resolutions.append(
            Resolution(
                conflict=conflict,
                likely_current_chunk_id=winner,
                rationale=(
                    f"[{winner}] is likely current ({', '.join(w_notes)}) "
                    f"vs [{loser}] ({', '.join(l_notes)})"
                ),
                confidence=confidence,
            )
        )
    return resolutions
