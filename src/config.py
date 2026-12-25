"""Central configuration.

Provider defaults to Google Gemini via its OpenAI-compatible endpoint
(free tier; get a key at https://aistudio.google.com, set GEMINI_API_KEY).

Any OpenAI-compatible provider works without code changes: set
LLM_API_KEY (or OPENROUTER_API_KEY), LLM_BASE_URL, AUDITOR_MODEL and
GENERATOR_MODEL in the environment or a local .env file. Keys stay local
and are never committed (.env is gitignored).
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "corpus"
EVALS_DIR = PROJECT_ROOT / "evals"
INDEX_DIR = PROJECT_ROOT / ".index"  # cached embeddings / BM25 index

def _load_dotenv() -> None:
    """Load KEY=value pairs from a .env file at the project root, if present.

    .env is gitignored, so keys never end up in the repo.
    """
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# LLM provider (OpenAI-compatible), env-overridable, Gemini defaults.
# Key precedence: LLM_API_KEY, then GEMINI_API_KEY, then OPENROUTER_API_KEY.
LLM_API_KEY = (
    os.environ.get("LLM_API_KEY")
    or os.environ.get("GEMINI_API_KEY")
    or os.environ.get("OPENROUTER_API_KEY")
    or ""
)
LLM_BASE_URL = os.environ.get(
    "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
)
# Free-tier note: quotas are PER MODEL. gemini-3.5-flash is capped at ~20
# requests/day, far too few for eval runs; flash-lite allows ~1000/day.
AUDITOR_MODEL = os.environ.get("AUDITOR_MODEL", "gemini-3.1-flash-lite")
GENERATOR_MODEL = os.environ.get("GENERATOR_MODEL", "gemini-3.1-flash-lite")

# Embeddings stay local and free
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking
CHUNK_MAX_CHARS = 900
CHUNK_OVERLAP_CHARS = 100

# Retrieval
TOP_K_DENSE = 8
TOP_K_BM25 = 8
TOP_K_FINAL = 6
RRF_K = 60  # reciprocal rank fusion constant

# Optional cross-encoder reranker (disabled by default; downloads a model)
RERANKER_ENABLED = os.environ.get("RERANKER_ENABLED", "").lower() in ("1", "true", "yes")
RERANKER_MODEL = os.environ.get(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
RERANK_CANDIDATES = 20

# Auditor mode: "llm" (default) or "nli" (cheap DeBERTa entailment, see src/nli.py)
AUDITOR_MODE = os.environ.get("AUDITOR_MODE", "llm").lower()
NLI_MODEL = os.environ.get("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
NLI_CONTRADICTION_THRESHOLD = float(os.environ.get("NLI_CONTRADICTION_THRESHOLD", "0.85"))
