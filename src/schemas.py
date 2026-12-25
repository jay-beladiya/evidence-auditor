"""Typed contracts for the evidence-auditor pipeline.

The central object is `AuditVerdict`. It is produced by the auditor *before*
any answer is generated, and the generator treats it as a gate, not a hint:

- sufficient      -> answer normally, cite chunks
- insufficient    -> forced abstention ("the retrieved documents don't answer this")
- contradictory   -> forced dual-attribution format, resolver output attached
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Corpus / retrieval
# ---------------------------------------------------------------------------

class ChunkMetadata(BaseModel):
    """Metadata attached to every chunk at ingestion time.

    `doc_date` and `version` are load-bearing: the conflict resolver uses them
    to rank which source is likely current.
    """

    source_id: str = Field(description="Stable document identifier, e.g. 'hr-policy-v2'")
    title: str
    doc_date: date = Field(description="Authoring/effective date of the document")
    version: str | None = Field(default=None, description="Document version label, e.g. 'v2'")
    section: str | None = Field(default=None, description="Section heading the chunk came from")
    authority: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Source authority tier: 3=official policy, 2=team doc, 1=informal copy",
    )


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    chunk: Chunk
    dense_score: float = 0.0
    bm25_score: float = 0.0
    fused_score: float = Field(default=0.0, description="Reciprocal-rank-fusion combined score")


# ---------------------------------------------------------------------------
# Audit verdict
# ---------------------------------------------------------------------------

class VerdictLabel(str, Enum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONTRADICTORY = "contradictory"


class Claim(BaseModel):
    """An atomic factual claim extracted from a chunk, relevant to the query."""

    chunk_id: str
    text: str = Field(description="The claim, restated atomically")


class ConflictPair(BaseModel):
    """Two claims that cannot both be true."""

    claim_a: Claim
    claim_b: Claim
    explanation: str = Field(description="Why these claims conflict")


class AuditVerdict(BaseModel):
    """Structured output of the evidence auditor. Gates generation."""

    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(description="Auditor's brief justification for the label")
    supporting_chunk_ids: list[str] = Field(
        default_factory=list, description="Chunks that actually bear on the query"
    )
    conflicts: list[ConflictPair] = Field(
        default_factory=list, description="Populated only when label == contradictory"
    )
    combination_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Multi-hop: chunks that jointly answer the query; none answers alone",
    )
    combination_justification: str = Field(
        default="",
        description="Multi-hop: how the combination chunks compose into an answer",
    )


# ---------------------------------------------------------------------------
# Conflict resolution
# ---------------------------------------------------------------------------

class Resolution(BaseModel):
    """Resolver output for one conflict pair. Never silently picks a winner:
    both sources are always surfaced in the final answer."""

    conflict: ConflictPair
    likely_current_chunk_id: str
    rationale: str = Field(
        description="Metadata-grounded explanation: recency, version, authority"
    )
    confidence: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Final answer
# ---------------------------------------------------------------------------

class AuditedAnswer(BaseModel):
    """What the pipeline returns to the caller: answer + the evidence audit."""

    query: str
    verdict: AuditVerdict
    resolutions: list[Resolution] = Field(default_factory=list)
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
