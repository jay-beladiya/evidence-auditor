"""Answer generation — both the vanilla baseline and the verdict-gated pipeline.

The gated path treats the AuditVerdict as a contract:
- insufficient  -> abstain; no LLM free-styling allowed
- contradictory -> dual-attribution template with resolver rationale
- sufficient    -> normal grounded answer with citations
"""

from __future__ import annotations

from .config import GENERATOR_MODEL
from .schemas import (
    AuditedAnswer,
    AuditVerdict,
    Resolution,
    RetrievedChunk,
    VerdictLabel,
)


def _format_context(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for r in retrieved:
        m = r.chunk.metadata
        blocks.append(
            f"[{r.chunk.chunk_id}] (title: {m.title}, date: {m.doc_date}, "
            f"version: {m.version or 'n/a'}, authority: {m.authority}/3)\n{r.chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Baseline: vanilla RAG (no auditor). This is the comparison target for evals.
# ---------------------------------------------------------------------------

BASELINE_SYSTEM = (
    "You are a helpful assistant answering questions from retrieved company documents. "
    "Answer the question using the provided context. Cite chunk ids in square brackets."
)


def generate_baseline(query: str, retrieved: list[RetrievedChunk]) -> str:
    from .llm import chat

    return chat(
        model=GENERATOR_MODEL,
        system=BASELINE_SYSTEM,
        user=f"Context:\n\n{_format_context(retrieved)}\n\nQuestion: {query}",
        max_tokens=600,
    )


# ---------------------------------------------------------------------------
# Gated generation
# ---------------------------------------------------------------------------

ABSTAIN_TEMPLATE = (
    "The retrieved documents don't answer this question. "
    "The closest material found was: {closest}. "
    "Consider rephrasing the question or checking whether the relevant document is indexed."
)

GATED_SUFFICIENT_SYSTEM = (
    "You are a careful assistant. Answer ONLY from the provided context chunks — the evidence "
    "auditor has verified they are sufficient. Cite chunk ids in square brackets after each "
    "claim. Do not add information beyond the chunks."
)

GATED_CONTRADICTORY_SYSTEM = (
    "You are a careful assistant. The evidence auditor found the retrieved sources CONTRADICT "
    "each other, and a resolver has ranked which is likely current.\n\n"
    "Write a natural answer that does the following, in this order, WITHOUT repeating these "
    "instructions or using numbered meta-labels:\n"
    "- Open by noting that the sources disagree on this question.\n"
    "- Present each conflicting source's claim in the form: 'According to <title> (<date>, "
    "<version>): <claim> [chunk_id]'.\n"
    "- Close by stating which source is likely current and why, grounded in the resolver "
    "rationale provided.\n\n"
    "Never blend the conflicting values into a single figure. Never omit the losing source. "
    "The answer should read like a helpful expert explaining a discrepancy, not like a form."
)


def generate_gated(
    query: str,
    retrieved: list[RetrievedChunk],
    verdict: AuditVerdict,
    resolutions: list[Resolution],
) -> AuditedAnswer:
    """Produce the final answer, with the verdict as a hard gate."""
    from .llm import chat


    if verdict.label == VerdictLabel.INSUFFICIENT:
        closest = ", ".join(
            f"{r.chunk.metadata.title} [{r.chunk.chunk_id}]" for r in retrieved[:2]
        ) or "nothing relevant"
        return AuditedAnswer(
            query=query,
            verdict=verdict,
            resolutions=[],
            answer=ABSTAIN_TEMPLATE.format(closest=closest),
            abstained=True,
        )

    if verdict.label == VerdictLabel.CONTRADICTORY:
        resolver_notes = "\n".join(
            f"- Conflict: {res.conflict.explanation}\n"
            f"  Likely current: [{res.likely_current_chunk_id}] — {res.rationale} "
            f"(confidence {res.confidence:.0%})"
            for res in resolutions
        )
        answer_text = chat(
            model=GENERATOR_MODEL,
            system=GATED_CONTRADICTORY_SYSTEM,
            user=(
                f"Context:\n\n{_format_context(retrieved)}\n\n"
                f"Resolver findings:\n{resolver_notes}\n\n"
                f"Question: {query}"
            ),
            max_tokens=800,
        )
        return AuditedAnswer(
            query=query,
            verdict=verdict,
            resolutions=resolutions,
            answer=answer_text,
            cited_chunk_ids=verdict.supporting_chunk_ids,
        )

    # sufficient
    answer_text = chat(
        model=GENERATOR_MODEL,
        system=GATED_SUFFICIENT_SYSTEM,
        user=f"Context:\n\n{_format_context(retrieved)}\n\nQuestion: {query}",
        max_tokens=600,
    )
    return AuditedAnswer(
        query=query,
        verdict=verdict,
        resolutions=[],
        answer=answer_text,
        cited_chunk_ids=verdict.supporting_chunk_ids,
    )
