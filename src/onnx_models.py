"""Optional ONNX Runtime backend: embeddings, reranker, and NLI without torch.

Install with: pip install 'evidence-auditor[onnx]'
Models are downloaded from Hugging Face on first use (quantized variants):
- embeddings: sentence-transformers/all-MiniLM-L6-v2 (onnx/model_quint8_avx2.onnx)
- reranker:   cross-encoder/ms-marco-MiniLM-L-6-v2 (onnx/model_quint8_avx2.onnx)
- NLI:        Xenova/nli-deberta-v3-base (onnx/model_quantized.onnx),
              a quantized export of cross-encoder/nli-deberta-v3-base

This exists so retrieval/NLI/reranker evals can run on CPU-only machines
where installing torch is impractical. The sentence-transformers path
remains the default for the main pipeline.
"""

from __future__ import annotations

import numpy as np

EMBED_REPO = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_FILE = "onnx/model_quint8_avx2.onnx"
RERANK_REPO = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_FILE = "onnx/model_quint8_avx2.onnx"
NLI_REPO = "Xenova/nli-deberta-v3-base"
NLI_FILE = "onnx/model_quantized.onnx"
NLI_LABELS = ["contradiction", "entailment", "neutral"]


def _load(repo: str, model_file: str):
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
    except ImportError as e:  # pragma: no cover - optional extra
        raise RuntimeError(
            "ONNX backend needs the optional extra: pip install 'evidence-auditor[onnx]'"
        ) from e
    try:
        model_path = hf_hub_download(repo, model_file, local_files_only=True)
        tokenizer_path = hf_hub_download(repo, "tokenizer.json", local_files_only=True)
    except Exception:
        model_path = hf_hub_download(repo, model_file)
        tokenizer_path = hf_hub_download(repo, "tokenizer.json")
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(tokenizer_path)
    return session, tokenizer


def _encode(tokenizer, texts: list[str], pairs: list[tuple[str, str]] | None = None):
    if pairs is not None:
        encodings = [tokenizer.encode(a, b) for a, b in pairs]
    else:
        encodings = [tokenizer.encode(t) for t in texts]
    max_len = min(512, max(len(e.ids) for e in encodings))
    input_ids = np.zeros((len(encodings), max_len), dtype=np.int64)
    attention = np.zeros((len(encodings), max_len), dtype=np.int64)
    type_ids = np.zeros((len(encodings), max_len), dtype=np.int64)
    for i, e in enumerate(encodings):
        n = min(len(e.ids), max_len)
        input_ids[i, :n] = e.ids
        attention[i, :n] = e.attention_mask
        type_ids[i, :n] = e.type_ids
    return input_ids, attention, type_ids


def _run(session, input_ids, attention, type_ids):
    feeds = {}
    names = {i.name for i in session.get_inputs()}
    if "input_ids" in names:
        feeds["input_ids"] = input_ids
    if "attention_mask" in names:
        feeds["attention_mask"] = attention
    if "token_type_ids" in names:
        feeds["token_type_ids"] = type_ids
    return session.run(None, feeds)[0]


class OnnxEmbedder:
    """all-MiniLM-L6-v2 mean-pooled embeddings, L2-normalized."""

    def __init__(self):
        self._session, self._tokenizer = _load(EMBED_REPO, EMBED_FILE)

    def encode(self, texts: list[str]) -> np.ndarray:
        input_ids, attention, type_ids = _encode(self._tokenizer, texts)
        hidden = _run(self._session, input_ids, attention, type_ids)
        mask = attention[:, :, None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.maximum(norms, 1e-9)).astype(np.float32)


class OnnxReranker:
    """ms-marco-MiniLM cross-encoder; callable (query, texts) -> scores."""

    def __init__(self):
        self._session, self._tokenizer = _load(RERANK_REPO, RERANK_FILE)

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        pairs = [(query, t) for t in texts]
        input_ids, attention, type_ids = _encode(self._tokenizer, [], pairs=pairs)
        logits = _run(self._session, input_ids, attention, type_ids)
        return [float(s) for s in np.asarray(logits).reshape(len(texts), -1)[:, 0]]


class OnnxNLI:
    """DeBERTa-v3-base NLI; classify(premise, hypothesis) -> label probs."""

    def __init__(self):
        self._session, self._tokenizer = _load(NLI_REPO, NLI_FILE)

    def classify(self, premise: str, hypothesis: str) -> dict[str, float]:
        input_ids, attention, type_ids = _encode(
            self._tokenizer, [], pairs=[(premise, hypothesis)]
        )
        logits = np.asarray(
            _run(self._session, input_ids, attention, type_ids)
        ).reshape(-1)
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        return {label: float(p) for label, p in zip(NLI_LABELS, probs)}
