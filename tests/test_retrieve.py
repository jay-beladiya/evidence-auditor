"""Retrieval tests with injected embeddings — no sentence-transformers download."""

import pathlib
from datetime import date

import numpy as np

from src.retrieve import HybridRetriever, load_embedding_cache, save_embedding_cache
from src.schemas import Chunk, ChunkMetadata


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source_id=chunk_id.split("::")[0],
            title=chunk_id,
            doc_date=date(2026, 1, 1),
            authority=2,
        ),
    )


CHUNKS = [
    _chunk("hr::pto", "Employees get flexible PTO days per year."),
    _chunk("pricing::pro", "The Pro plan costs 99 dollars per seat."),
    _chunk("office::wifi", "Guests use the Company-Guest Wi-Fi network."),
]
EMBEDDINGS = np.eye(3, dtype=np.float32)


def test_npz_cache_roundtrip(tmp_path):
    path = tmp_path / "emb-test.npz"
    save_embedding_cache(path, EMBEDDINGS)
    loaded = load_embedding_cache(path)
    assert loaded.shape == (3, 3)
    assert np.allclose(loaded, EMBEDDINGS)


def test_search_with_injected_embeddings(monkeypatch):
    retriever = HybridRetriever(chunks=CHUNKS, embeddings=EMBEDDINGS)
    monkeypatch.setattr(
        retriever, "_embed_query", lambda q: np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    results = retriever.search("PTO days", top_k=2)
    assert results[0].chunk.chunk_id == "hr::pto"
    assert len(results) == 2


def test_reranker_hook_reorders(monkeypatch):
    def reranker(query, texts):
        # Prefer the pricing chunk regardless of fused order.
        return [10.0 if "Pro plan" in t else 0.0 for t in texts]

    retriever = HybridRetriever(chunks=CHUNKS, embeddings=EMBEDDINGS, reranker=reranker)
    monkeypatch.setattr(
        retriever, "_embed_query", lambda q: np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    results = retriever.search("PTO days", top_k=2)
    assert results[0].chunk.chunk_id == "pricing::pro"


def test_no_pickle_in_retrieve():
    from src import retrieve

    source = pathlib.Path(retrieve.__file__).read_text(encoding="utf-8")
    assert "pickle" not in source.replace("allow_pickle=False", "").replace(
        "never unpickle", ""
    )
