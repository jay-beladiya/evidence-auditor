"""Conflict resolver: given contradictory claims, rank which source is likely
current — and explain why. It NEVER silently picks a winner; the generator is
required to surface both sources.

v0 is a deterministic, metadata-grounded heuristic (that's a feature: the
rationale is auditable). Scoring per conflicting chunk:

    recency   — newer doc_date wins (dominant signal)
    version   — higher version label wins when comparable (v3 > v2 > v1)
    authority — official policy (3) > team doc (2) > informal copy (1)

TODO(v1): add supersession detection — docs that literally say "supersedes
          the <date> policy" should hard-win over anything older.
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
