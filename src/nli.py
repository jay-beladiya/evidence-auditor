"""Cheap NLI auditor option: DeBERTa entailment instead of an LLM call.

Interface first: an NLI client is any object with
`classify(premise, hypothesis) -> dict` returning probabilities for
{"entailment", "neutral", "contradiction"}. The default client lazily
loads a Hugging Face cross-encoder (optional `nli` extra: transformers +
torch — a large download, so it is never imported unless AUDITOR_MODE=nli).

How the verdict is derived without an LLM:
1. Split retrieved chunks into sentences; keep sentences sharing a content
   word with the query (candidate claims).
2. Pairwise-check claims from *different* chunks with the NLI model.
   Contradiction probability >= threshold -> conflict pair.
3. No relevant claim sentences -> insufficient. Conflicts -> contradictory.
   Otherwise -> sufficient (combination ids set when claims span chunks).

This is deliberately cruder than the LLM auditor (no true claim
extraction); it exists to measure the cost/quality tradeoff, and the LLM
path remains the fallback. Unit tests inject a mock client.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Protocol

from .config import NLI_CONTRADICTION_THRESHOLD, NLI_MODEL
from .schemas import (
    AuditVerdict,
    Claim,
    ConflictPair,
    RetrievedChunk,
    VerdictLabel,
)

_STOP = {
    "the", "a", "an", "is", "are", "do", "does", "how", "what", "when",
    "where", "which", "who", "can", "i", "we", "our", "per", "to", "of",
    "in", "on", "for", "and", "or", "many", "much",
}
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


class NLIClient(Protocol):
    def classify(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Return {'entailment': p, 'neutral': p, 'contradiction': p}."""
        ...


class DeBERTaNLI:
    """Lazy Hugging Face cross-encoder client (optional `nli` extra)."""

    def __init__(self, model: str = NLI_MODEL):
        self.model_name = model
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "NLI mode needs the optional extra: pip install 'evidence-auditor[nli]' "
                    "(transformers + torch). Or set AUDITOR_MODE=llm."
                ) from e
            self._model = CrossEncoder(self.model_name)
        return self._model

    def classify(self, premise: str, hypothesis: str) -> dict[str, float]:  # pragma: no cover
        import numpy as np

        logits = np.asarray(self._load().predict([(premise, hypothesis)]))[0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        # cross-encoder/nli-deberta-v3-base label order:
        labels = ["contradiction", "entailment", "neutral"]
        return {label: float(p) for label, p in zip(labels, probs)}


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 2}


def extract_candidate_claims(
    query: str, retrieved: list[RetrievedChunk], max_claims: int = 12
) -> list[Claim]:
    """Sentences from retrieved chunks that share a content word with the query."""
    query_words = _content_words(query)
    claims: list[Claim] = []
    for r in retrieved:
        for sentence in _SENTENCE_RE.split(" ".join(r.chunk.text.split())):
            sentence = sentence.strip(" -*#")
            if len(sentence) < 15:
                continue
            if _content_words(sentence) & query_words:
                claims.append(Claim(chunk_id=r.chunk.chunk_id, text=sentence))
    return claims[:max_claims]


def find_contradictions(
    claims: list[Claim],
    client: NLIClient,
    threshold: float = NLI_CONTRADICTION_THRESHOLD,
) -> list[ConflictPair]:
    """Pairwise cross-chunk contradiction check via the NLI client."""
    conflicts: list[ConflictPair] = []
    for a, b in combinations(claims, 2):
        if a.chunk_id == b.chunk_id:
            continue
        # Check both directions; NLI is not symmetric.
        p_ab = client.classify(a.text, b.text).get("contradiction", 0.0)
        p_ba = client.classify(b.text, a.text).get("contradiction", 0.0)
        # Both directions must agree: one-directional contradiction is
        # common for unrelated sentences and destroys precision (measured
        # on the 63-question eval: precision 0.33 with max()).
        p = min(p_ab, p_ba)
        if p >= threshold:
            conflicts.append(
                ConflictPair(
                    claim_a=a,
                    claim_b=b,
                    explanation=f"NLI contradiction probability {p:.2f} >= {threshold:.2f}",
                )
            )
    return conflicts


def audit_with_nli(
    query: str,
    retrieved: list[RetrievedChunk],
    client: NLIClient | None = None,
    threshold: float = NLI_CONTRADICTION_THRESHOLD,
) -> AuditVerdict:
    client = client or DeBERTaNLI()
    claims = extract_candidate_claims(query, retrieved)
    if not claims:
        return AuditVerdict(
            label=VerdictLabel.INSUFFICIENT,
            confidence=0.6,
            reasoning="NLI auditor: no retrieved sentence shares content words with the query.",
            supporting_chunk_ids=[],
        )
    conflicts = find_contradictions(claims, client, threshold)
    supporting = sorted({c.chunk_id for c in claims})
    if conflicts:
        return AuditVerdict(
            label=VerdictLabel.CONTRADICTORY,
            confidence=0.75,
            reasoning=f"NLI auditor: {len(conflicts)} cross-chunk contradiction(s) detected.",
            supporting_chunk_ids=supporting,
            conflicts=conflicts,
        )
    combination = supporting if len(supporting) > 1 else []
    return AuditVerdict(
        label=VerdictLabel.SUFFICIENT,
        confidence=0.65,
        reasoning="NLI auditor: relevant claims found, no contradictions detected.",
        supporting_chunk_ids=supporting,
        combination_chunk_ids=combination,
        combination_justification=(
            "Claims span multiple chunks; each contributes part of the answer."
            if combination
            else ""
        ),
    )
