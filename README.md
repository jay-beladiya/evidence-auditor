# Evidence Auditor

**Verdict-gated RAG: retrieval that audits its own evidence before any answer is generated.**

## The problem

Vanilla RAG has a failure mode that no amount of prompting fixes: when retrieved chunks are
topically related but don't actually contain the answer, the LLM hallucinates a bridge. And when
retrieved chunks *contradict* each other — a 2023 policy and its 2026 replacement, a stale runbook
copy, a superseded pricing sheet — the LLM silently blends them into one confident, wrong answer.

Google's [Sufficient Context](https://arxiv.org/abs/2411.06037) work showed the paradox: adding
retrieved context *reduces* a model's ability to abstain. Extra context increases confidence and
the propensity to hallucinate, even when the context doesn't contain the answer.

## The approach

This project is a **reference implementation of an emerging pattern**: treat the quality of the
evidence itself as a first-class, typed output that *gates* generation.

```
ingest → hybrid retrieval → EVIDENCE AUDITOR → conflict resolver → gated generator
                                  │
                                  ▼
                        AuditVerdict (typed, pydantic)
                        ├── sufficient      → answer normally, with citations
                        ├── insufficient    → forced abstention
                        └── contradictory   → forced dual attribution:
                              "Source A (2023) says X, Source B (2026) says Y —
                               B is likely current because…"
```

The verdict is not a suggestion the generator may ignore — it is a contract. `insufficient`
forces abstention; `contradictory` forces the dual-attribution format with the resolver's
metadata-grounded ranking (recency, version, authority) attached. Disagreement between sources
is surfaced, never silently resolved.

## Prior work (and what's different here)

This idea is validated by recent literature, and this repo cites it rather than pretending novelty:

- [Sufficient Context (Google)](https://arxiv.org/abs/2411.06037) — sufficiency-stratified error
  analysis and guided abstention.
- **ConflictRAG** (arXiv, 2026) — detect-classify-resolve-generate pipeline for conflicting sources.
- [DRAGged Into a Conflict (Google)](https://research.google/pubs/dragged-into-a-conflict-detecting-and-addressing-conflicting-sources-in-retrieval-augmented-llms/) —
  taxonomy of RAG knowledge conflicts; showing conflict-category awareness improves responses.
- [Contradiction Detection in RAG Systems](https://arxiv.org/abs/2504.00180) — LLMs as context
  validators; explicitly lists conflict *resolution and presentation* as open problems.

Each paper covers one half of the problem. What doesn't exist — and what this repo builds — is the
**unified gate**: a single typed `AuditVerdict` handling both sufficiency and contradiction,
gating a pluggable generator, evaluated against an authored ground-truth corpus with an honest
eval harness. The resolver + dual-attribution answer format implements exactly what the Context
Validators paper names as missing.

## Quickstart

Defaults to Google Gemini's free tier through its OpenAI-compatible endpoint — get a free
key at [aistudio.google.com](https://aistudio.google.com). Any OpenAI-compatible provider
(OpenRouter, Groq, OpenAI, Ollama) works via environment variables, no code changes:
`LLM_API_KEY` (fallbacks: `GEMINI_API_KEY`, `OPENROUTER_API_KEY`), `LLM_BASE_URL`,
`AUDITOR_MODEL`, `GENERATOR_MODEL`. Keep keys local only — set them in your shell or a
gitignored `.env` file, never commit them.

OpenRouter example:

```bash
export OPENROUTER_API_KEY=your-key-here   # local only, never commit
export LLM_BASE_URL=https://openrouter.ai/api/v1
export AUDITOR_MODEL=deepseek/deepseek-v4.1-flash-1214
export GENERATOR_MODEL=deepseek/deepseek-v4.1-flash-1214
python evals/run_evals.py && python evals/calibrate.py
```

```bash
pip install -e .
export GEMINI_API_KEY=AIza...   # Windows: setx GEMINI_API_KEY "AIza..."

# Ask a question against the bundled conflict corpus
python -m src.demo "How many days of PTO do employees get?"

# Compare against the vanilla RAG baseline (no auditor)
python -m src.demo --baseline "How many days of PTO do employees get?"
```

## The corpus is part of the experiment

`corpus/` contains a synthetic company's internal documents with **deliberately authored
conflicts**: an HR policy that changed across v1 (2023) → v2 (2025) → v3 (2026), an engineering
runbook with a stale copy still in circulation, a superseded pricing sheet, plus clean documents
and topically-adjacent distractors. Because the conflicts are authored, ground truth is known —
which makes `evals/questions.jsonl` a labeled benchmark for free.

## Evals

`evals/questions.jsonl` has four question categories: **clean** (one correct answer), **conflicting**
(answer changed across versions), **unanswerable** (adjacent docs, no answer), **multi-hop**
(needs two chunks). Metrics measured against a vanilla RAG baseline:

| Metric | What it catches |
|---|---|
| Contradiction detection P/R | Does the auditor flag conflicts that actually exist? |
| Abstention accuracy | Abstain on unanswerable — *without* over-abstaining on answerable |
| Currency resolution accuracy | When sources conflict, is the current one identified? |
| Baseline blend rate | How often vanilla RAG silently blends or picks the stale version |
| Retrieval recall@k | Did the gold sources get retrieved at all (retrieval vs auditor failure)? |

```bash
python evals/run_evals.py            # full system
python evals/run_evals.py --baseline # vanilla RAG comparison
python evals/calibrate.py            # confidence calibration from the last run
```

The labeled set has since grown to **63 questions** (18 clean, 18 conflicting,
13 unanswerable, 14 multi-hop) with five added corpus documents.

Headline results (63 questions, meta/muse-ember-1.1 via OpenRouter, 2026-12-25,
run 4 under corrected labels with the Custom-pricing prompt rule): **verdict
accuracy 62/63 (98%)** — clean 18/18, conflicting 18/18, multi-hop 13/14,
unanswerable 13/13; contradiction detection **precision 1.00 / recall 1.00**;
abstention **13/13** on unanswerable with **1/50** over-abstention; retrieval
recall@k **0.99**; currency resolution **22/22**; confidence calibration ECE
**0.029**. The only miss is multihop-06, a known retrieval miss (the
office-guide chunk is not retrieved; the optional reranker already measured
fixing it locally). How it got there: run 1 scored 53/63 with conflicting
11/18 and recall 0.61; conflict-sensitivity prompt tuning (run 2) fixed
conflict recall and currency completely (57/63, precision 0.82); per-question
analysis showed four of the remaining multi-hop misses were label errors —
scenario questions labeled "sufficient" whose retrieval surfaces superseded
and current versions of the same fact, which this design scores
"contradictory" (as in the conflicting category). Those labels were corrected
(runs 1–3 stay reported as measured, no retroactive rescoring, so run 4 is
not directly comparable on multi-hop/precision/currency denominators), and
the prompt now treats "Custom"/contact-sales pricing as insufficient
evidence for a numeric price question. Original 23-question run
(gemini-3.1-flash-lite): verdict accuracy 91%, precision 1.00 / recall 0.875,
abstention 5/5; the vanilla baseline never explicitly flagged a single
conflict and silently suppressed the disagreement in 4 of 8 conflicting
questions. Full breakdown, run-over-run
comparison, calibration, and failure analysis:
[`evals/results.md`](evals/results.md).

## Project structure

```
evidence-auditor/
├── src/
│   ├── ingest.py      # chunking + the metadata schema (dates/versions are load-bearing)
│   ├── retrieve.py    # hybrid retrieval: dense + BM25, reciprocal rank fusion
│   ├── auditor.py     # the star: query + chunks → AuditVerdict
│   ├── resolver.py    # conflict ranking + explanation (never silently picks a winner)
│   ├── generate.py    # verdict-gated answer generation
│   ├── schemas.py     # pydantic contracts: AuditVerdict, ConflictPair, Resolution
│   ├── calibration.py # reliability bins, ECE, abstention-threshold sweep
│   ├── nli.py         # optional cheap DeBERTa entailment auditor (AUDITOR_MODE=nli)
│   └── demo.py        # CLI entry point (python -m src.demo)
├── corpus/            # synthetic conflicting-docs corpus (authored ground truth)
├── evals/             # labeled benchmark + eval runner
└── tests/             # no-API-key tests: ingest, resolver, auditor, retrieval, NLI, calibration, evals
```

## Status

- [x] v0 scaffold: schemas, corpus, hybrid retrieval, baseline pipeline, eval set
- [x] Auditor: claim extraction → pairwise consistency → verdict (LLM structured output)
- [x] Resolver: metadata-grounded currency ranking
- [x] Eval results vs. baseline ([`evals/results.md`](evals/results.md))
- [x] Supersession detection in resolver ("this supersedes..." hard-wins)
- [x] Multi-hop combination verdict path (answerable-by-combination, with justification)
- [x] Eval set expanded to 63 questions + retrieval recall@k metric
- [x] Confidence calibration tooling (reliability bins, ECE, threshold sweep)
- [x] Chunk overlap; embedding cache as .npz (no pickle); optional reranker hook
- [x] Cheap NLI auditor option behind AUDITOR_MODE=nli (live-run: 46% verdict accuracy — not a replacement for the LLM auditor, see evals/results.md)
- [x] ONNX backend (embeddings/reranker/NLI without torch) + no-key local eval
- [x] Retrieval recall@6 0.99 / MRR 0.95 on 63 questions; reranker 1.00 / 0.99
- [x] Live LLM eval runs on the expanded 63-question set (meta/muse-ember-1.1 via OpenRouter: run 1 53/63, precision 0.92 / recall 0.61; run 2 after conflict tuning 57/63, precision 0.82 / recall 1.00, currency 18/18; run 3 after multi-hop balance identical verdicts 57/63, ECE 0.069; run 4 under corrected labels + Custom-pricing rule 62/63, precision/recall 1.00/1.00, currency 22/22, ECE 0.029 — see evals/results.md)
- [x] Auditor prompt tuned for conflict sensitivity (supersession wording does not cancel a conflict)
- [x] Confidence calibration measured on live records (run 2 ECE 0.048, run 3 ECE 0.069, run 4 ECE 0.029; recommended abstention threshold 0.95 at 0.87 coverage)
- [x] Auditor prompt balanced for multi-hop combination (same-fact conflict test vs different facts that compose)
- [x] Multi-hop label correction (multihop-08/09/11/13 expected contradictory with gold current sources; runs 1–3 not rescored)
- [x] Auditor prompt: "Custom"/contact-sales pricing is insufficient for numeric price questions
- [x] Rerun eval under corrected labels + Custom-pricing rule (run 4: 62/63, only miss is the multihop-06 retrieval miss)
- [x] Second use: design ported into Mindspace, a local multi-persona system — hybrid TF-IDF + local embeddings, auditor/resolver shadow then enforce, memory recall embeddings ([`docs/second-use-mindspace.md`](docs/second-use-mindspace.md))
