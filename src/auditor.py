"""The evidence auditor — the star of the project.

Takes the query + retrieved chunks and produces an AuditVerdict BEFORE any
answer is generated. Default is a single LLM call with forced function
calling: claim extraction -> pairwise consistency -> verdict.

Set AUDITOR_MODE=nli for the cheap DeBERTa entailment path (src/nli.py);
the LLM path remains the fallback. Confidence calibration against the
labeled eval set lives in src/calibration.py / evals/calibrate.py.
"""

from __future__ import annotations

from .config import AUDITOR_MODE, AUDITOR_MODEL
from .schemas import AuditVerdict, RetrievedChunk

AUDITOR_SYSTEM = """\
You are an evidence auditor for a retrieval system. You do NOT answer the user's question.
Your only job is to judge whether the retrieved chunks can answer it.

Work in three steps:
1. CLAIM EXTRACTION: from each chunk, extract the atomic claims relevant to the query.
   Ignore chunk content irrelevant to the query.
2. PAIRWISE CONSISTENCY: compare claims across chunks. Two claims conflict when they cannot
   both be true (different values for the same fact, e.g. "15 days PTO" vs "20 days PTO").
   Claims about the same topic at different specificity are NOT conflicts.
   CONFLICT SENSITIVITY — read carefully, this is where auditors fail:
   - Different values, dates, versions, prices, limits, or procedures for the same fact
     ARE a conflict, even when one chunk is clearly newer. Recency does not erase the
     disagreement; it only tells the resolver which side is likely current.
   - Supersession/replacement wording ("this replaces the FY2025 sheet", "supersedes
     v2", "effective 2026, previous policy withdrawn") does NOT make the verdict
     "sufficient". If incompatible values are present in the retrieved chunks, the
     verdict is "contradictory" and you list the conflicting pair — the resolver,
     not you, handles currency ranking and supersession. Your job is to surface the
     disagreement, never to silently resolve it.
   - A timeline is still a conflict: chunks presenting the same fact at different
     values across versions/years conflict with each other for a present-tense query,
     even if each was true in its own period.
   - Specificity differences alone are not conflicts: "20 days PTO" vs "20 days PTO,
     accrued monthly" agree; "20 days PTO" vs "25 days PTO" conflict.
   Examples:
   - Query "How many PTO days do employees get?" Chunks: v1 (2023) "15 days",
     v3 (2026) "20 days" -> "contradictory", pair (15 days, 20 days). NOT
     "sufficient" just because v3 is newest.
   - Query "What is the Pro plan price?" Chunks: FY2025 sheet "$49", FY2026 sheet
     "$59 — this replaces the FY2025 sheet" -> "contradictory", pair ($49, $59).
     The replacement wording goes to the resolver; it does not cancel the conflict.
   CONFLICT vs COMBINATION — apply this test before flagging:
   - A conflict requires the SAME fact or attribute, for the same scope, with
     incompatible values: the two claims cannot both be true at once. Before
     flagging a pair, ask: "Could both claims be true simultaneously?" If yes,
     they are not a conflict, however different they look.
   - Different facts or attributes that combine are multi-hop evidence, NOT a
     contradiction: a rate and a headcount, a budget cap and an approval
     threshold, an eligibility rule and a procedure, a general policy and a
     narrower exception. When such pieces jointly answer the query, the verdict
     is "sufficient" by combination (fill combination_chunk_ids and
     combination_justification), not "contradictory".
   - A numeric difference alone is not a conflict. Numbers conflict only when
     they are values of the same quantity, in the same unit and scope (e.g. two
     different PTO allowances). Numbers measuring different quantities — a cap
     vs a threshold, a per-seat price vs a seat count, a monthly stipend vs an
     annual budget — cannot contradict each other; they compose.
   - A rule plus its exception is not a conflict when the exception has a
     narrower scope than the rule; it is a conflict only if both claim to govern
     the same case with incompatible outcomes.
   Examples:
   - Query "An employee wants a $900 online course. Can the learning budget cover
     it and what approval is needed?" Chunks: "$2,000 annual learning budget" and
     "single items over $500 need manager approval" -> "sufficient" by
     combination. $2,000 and $500 are different quantities (cap vs approval
     threshold); both are true at once. NOT "contradictory".
   - Query "A team wants 12 Pro seats. What is the total?" Chunks: "Pro is
     $99/seat/month" and a seat count of 12 -> "sufficient" by combination
     (rate x headcount), not a conflict between 99 and 12.
3. VERDICT:
   - "sufficient": the claims collectively answer the query, no conflicts among the claims
     that matter for this query.
   - "sufficient" BY COMBINATION (multi-hop): no single chunk answers the query, but two
     or more chunks jointly do — each contributes a necessary piece and the pieces compose
     without a speculative leap. This is still "sufficient", NOT "insufficient": fill
     combination_chunk_ids with the composing chunks and combination_justification with
     one sentence per chunk stating what it contributes. Example: a guest-Wi-Fi rule in
     one chunk plus a corporate-SSID certificate rule in another jointly answer whether
     a guest laptop may join the corporate network. Multi-hop pieces coming from
     different documents, or carrying different numbers for different quantities,
     does not make them contradictory — see the conflict-vs-combination test above.
   - "insufficient": chunks are topically related but the answer is not actually present,
     even combining all of them. Do not credit vague or adjacent information as an answer,
     and do not invent a bridge the chunks do not support. Vague non-answers do not
     become answers by being on-topic: "Custom", "contact sales", "quote-based",
     "pricing on request", "varies", or "case by case" state that no fixed value is
     published — they are NOT a numeric price, limit, or date. If the query asks for a
     starting/per-seat price (or any specific value) and the only evidence is
     "Custom"/contact-sales wording, the verdict is "insufficient", however relevant
     the chunk is. Example: query "What per-seat price does the Enterprise plan start
     at?" with a pricing table row "Enterprise | Custom | Dedicated CSM" ->
     "insufficient"; the table confirms the plan exists but publishes no price.
   - "contradictory": two or more chunks give incompatible answers to this query —
     same fact, same scope, values that cannot both be true. List every
     conflicting claim pair. When in doubt between "sufficient" and
     "contradictory" because one source looks newer or claims to supersede the
     other, choose "contradictory" — a false conflict flag costs a dual-attribution
     answer, a missed conflict costs a silently wrong one. But when the doubt is
     whether two claims are even about the same fact, apply the
     could-both-be-true test first: different facts that compose are
     "sufficient" by combination, not a conflict.

Judge only relative to the query. Conflicts between claims irrelevant to the query do not
make the verdict "contradictory".
"""

_CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "chunk_id": {"type": "string"},
        "text": {"type": "string"},
    },
    "required": ["chunk_id", "text"],
}

VERDICT_TOOL = {
    "name": "submit_verdict",
    "description": "Submit the structured audit verdict.",
    "parameters": {
        "type": "object",
        "properties": {
            "label": {
                "type": "string",
                "enum": ["sufficient", "insufficient", "contradictory"],
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reasoning": {"type": "string"},
            "supporting_chunk_ids": {"type": "array", "items": {"type": "string"}},
            "combination_chunk_ids": {"type": "array", "items": {"type": "string"}},
            "combination_justification": {"type": "string"},
            "conflicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim_a": _CLAIM_SCHEMA,
                        "claim_b": _CLAIM_SCHEMA,
                        "explanation": {"type": "string"},
                    },
                    "required": ["claim_a", "claim_b", "explanation"],
                },
            },
        },
        "required": ["label", "confidence", "reasoning", "supporting_chunk_ids"],
    },
}


def audit(
    query: str,
    retrieved: list[RetrievedChunk],
    mode: str | None = None,
    nli_client=None,
) -> AuditVerdict:
    """Run the evidence audit. Returns a typed verdict that gates generation.

    mode="llm" (default) uses the structured LLM call; mode="nli" uses the
    cheap entailment auditor in src/nli.py (inject nli_client in tests).
    """
    if (mode or AUDITOR_MODE) == "nli":
        from .nli import audit_with_nli

        return _sanitize_chunk_ids(audit_with_nli(query, retrieved, client=nli_client))
    from .llm import chat_structured

    context = "\n\n---\n\n".join(
        f"[{r.chunk.chunk_id}] (date: {r.chunk.metadata.doc_date}, "
        f"version: {r.chunk.metadata.version or 'n/a'})\n{r.chunk.text}"
        for r in retrieved
    )

    raw = chat_structured(
        model=AUDITOR_MODEL,
        system=AUDITOR_SYSTEM,
        user=f"Query: {query}\n\nRetrieved chunks:\n\n{context}",
        tool=VERDICT_TOOL,
    )
    verdict = AuditVerdict.model_validate(raw)
    return _sanitize_chunk_ids(verdict)


def _sanitize_chunk_ids(verdict: AuditVerdict) -> AuditVerdict:
    """Models sometimes echo chunk ids with the display brackets ('[id]').
    Strip them so downstream id matching (resolver, citations) works."""

    def clean(chunk_id: str) -> str:
        return chunk_id.strip().strip("[]")

    verdict.supporting_chunk_ids = [clean(c) for c in verdict.supporting_chunk_ids]
    verdict.combination_chunk_ids = [clean(c) for c in verdict.combination_chunk_ids]
    for pair in verdict.conflicts:
        pair.claim_a.chunk_id = clean(pair.claim_a.chunk_id)
        pair.claim_b.chunk_id = clean(pair.claim_b.chunk_id)
    return verdict
