"""Hybrid retrieval: dense embeddings + BM25, combined with reciprocal rank fusion.

Deliberately commodity — the project's novelty lives in auditor.py/resolver.py.
Embeddings are computed locally (sentence-transformers) and cached in .index/
as .npz (loaded with allow_pickle=False — never unpickle cache files).

An optional cross-encoder reranker can reorder the fused candidates:
pass `reranker=` (any callable (query, texts) -> scores) or set
RERANKER_ENABLED=1 to lazily load RERANKER_MODEL. Disabled by default.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import (
    EMBEDDING_MODEL,
    INDEX_DIR,
    RERANK_CANDIDATES,
    RERANKER_ENABLED,
    RERANKER_MODEL,
    RRF_K,
    TOP_K_BM25,
    TOP_K_DENSE,
    TOP_K_FINAL,
)
from .ingest import load_corpus
from .schemas import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def save_embedding_cache(path: Path, embeddings: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, embeddings=np.asarray(embeddings, dtype=np.float32))


def load_embedding_cache(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["embeddings"])


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        embeddings: np.ndarray | None = None,
        reranker: Callable[[str, list[str]], list[float]] | None = None,
    ):
        self.chunks = chunks if chunks is not None else load_corpus()
        self.bm25 = BM25Okapi([_tokenize(c.text) for c in self.chunks])
        self._model = None  # lazy; loaded once, reused across queries
        self._reranker = reranker
        self.embeddings = (
            np.asarray(embeddings, dtype=np.float32)
            if embeddings is not None
            else self._load_or_build_embeddings()
        )

    def _get_reranker(self):
        if self._reranker is None and RERANKER_ENABLED:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(RERANKER_MODEL)
            self._reranker = lambda q, texts: [
                float(s) for s in model.predict([(q, t) for t in texts])
            ]
        return self._reranker

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBEDDING_MODEL)
        return self._model

    # -- dense ---------------------------------------------------------------

    def _corpus_fingerprint(self) -> str:
        h = hashlib.sha256()
        for c in self.chunks:
            h.update(c.chunk_id.encode())
            h.update(c.text.encode())
        return h.hexdigest()[:16]

    def _load_or_build_embeddings(self) -> np.ndarray:
        INDEX_DIR.mkdir(exist_ok=True)
        cache = INDEX_DIR / f"emb-{self._corpus_fingerprint()}.npz"
        if cache.exists():
            return load_embedding_cache(cache)
        emb = self._get_model().encode(
            [c.text for c in self.chunks], normalize_embeddings=True, show_progress_bar=False
        )
        save_embedding_cache(cache, emb)
        return np.asarray(emb, dtype=np.float32)

    def _embed_query(self, query: str) -> np.ndarray:
        return self._get_model().encode([query], normalize_embeddings=True)[0]

    # -- search --------------------------------------------------------------

    def search(self, query: str, top_k: int = TOP_K_FINAL) -> list[RetrievedChunk]:
        dense_scores = self.embeddings @ self._embed_query(query)
        bm25_scores = np.asarray(self.bm25.get_scores(_tokenize(query)))

        dense_rank = np.argsort(-dense_scores)[:TOP_K_DENSE]
        bm25_rank = np.argsort(-bm25_scores)[:TOP_K_BM25]

        # Reciprocal rank fusion
        fused: dict[int, float] = {}
        for rank, idx in enumerate(dense_rank):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(bm25_rank):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (RRF_K + rank + 1)

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        reranker = self._get_reranker()
        if reranker is not None and ranked:
            candidates = ranked[: max(top_k, RERANK_CANDIDATES)]
            scores = reranker(query, [self.chunks[idx].text for idx, _ in candidates])
            ranked = [
                pair
                for pair, _ in sorted(
                    zip(candidates, scores), key=lambda ps: -ps[1]
                )
            ] + ranked[len(candidates):]
        top = ranked[:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                dense_score=float(dense_scores[idx]),
                bm25_score=float(bm25_scores[idx]),
                fused_score=score,
            )
            for idx, score in top
        ]


if __name__ == "__main__":
    import sys

    retriever = HybridRetriever()
    for r in retriever.search(sys.argv[1] if len(sys.argv) > 1 else "How many PTO days do I get?"):
        m = r.chunk.metadata
        print(f"{r.fused_score:.4f}  {r.chunk.chunk_id}  [{m.doc_date} {m.version or '-'}]")
