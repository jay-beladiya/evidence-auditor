"""Central configuration.

Provider: Google Gemini via its OpenAI-compatible endpoint (free tier).
Get a key at https://aistudio.google.com and set GEMINI_API_KEY.

To switch providers later, change LLM_API_KEY / LLM_BASE_URL and the two
model names — see src/llm.py for base URLs of other providers.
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

# LLM provider (OpenAI-compatible)
LLM_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Free-tier note: quotas are PER MODEL. gemini-3.5-flash is capped at ~20
# requests/day, far too few for eval runs; flash-lite allows ~1000/day.
AUDITOR_MODEL = "gemini-3.1-flash-lite"      # structured verdict extraction
GENERATOR_MODEL = "gemini-3.1-flash-lite"    # gated answer generation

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
