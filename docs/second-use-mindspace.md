# Second use: Mindspace

Evidence Auditor was first built and evaluated as a standalone project
(63 labeled questions, verdict accuracy 62/63, contradiction precision/recall
1.00, calibration ECE 0.029 — see [`evals/results.md`](../evals/results.md)).
On 2026-12-25 the same design was ported into **Mindspace**, a local
multi-persona AI system running on a Windows PC: six personas (Orion, Nova,
Vega, Cosmo, Orbit, Eclipse) in a house UI and Discord, with an Obsidian
vault as long-term knowledge and a SQLite memory store. This document records
what was ported, what was measured, and what is still unproven.

## Starting point in Mindspace

Before the port, Mindspace knowledge search was TF-IDF keyword matching only
over vault chunks, and memory recall was keyword overlap plus importance and
age decay. There was no embedding retrieval, no verdict gate, and no
abstention path: stale and current notes could be blended silently, and
paraphrased questions missed relevant chunks.

An eval set was built first, from real vault/profile content: 46 questions
(clean 10, paraphrase 10, conflicting 8, multi-hop 6, unanswerable 6,
recall 6), each labeled with expected verdict and expected sources.
Baseline TF-IDF recall@6 was **0.744** overall and **0.400** on paraphrase
questions — the weakness embeddings needed to fix, with a gate of +20 points
on paraphrase and no clean-category regression.

## What was ported

### Hybrid retrieval

TF-IDF top-20 plus dense top-20, fused with reciprocal rank fusion (k=60),
returning top-6 chunks with citations preserved. Dense embeddings use
`nomic-embed-text` through a local Ollama instance, pinned to localhost:
vault text never leaves the machine for indexing or search. Vectors are
stored additively in the existing SQLite database, keyed by chunk hash and
model, embedded incrementally. If Ollama or the model is unavailable,
retrieval falls back silently to TF-IDF. A config flag selects shadow
(compute and log, answers unchanged), on, or off (rollback).

Lab measurement on the 46-question fixture (dense ranker was
all-MiniLM-L6-v2 ONNX, a labeled stand-in because the lab machine had no
Ollama; the PC runs nomic-embed-text):

| Ranker | Overall | Clean | Paraphrase | Conflicting | Multi-hop | Recall | MRR |
|---|---|---|---|---|---|---|---|
| TF-IDF | 0.744 | 0.900 | 0.400 | 0.938 | 0.833 | 0.667 | 0.525 |
| Dense only | 0.780 | 0.700 | 0.900 | 0.750 | 0.833 | 0.667 | 0.534 |
| **Hybrid RRF** | **0.854** | **1.000** | **0.800** | 0.875 | 0.833 | 0.667 | 0.498 |

Paraphrase recall@6 improved **0.400 → 0.800** (+40 points, target +20),
clean improved 0.900 → 1.000, overall 0.744 → 0.854. Honest caveats: MRR
slipped slightly (0.525 → 0.498, gold chunks found but ranked lower),
conflicting dipped 0.938 → 0.875, and the recall category was flat in this
lab. Dense alone was paraphrase-strong but weak on clean/conflicting, which
is why the hybrid shape was kept. Live on the PC, hybrid retrieval indexed
37 notes / 312 chunks with 311 embeddings at first check.

### Auditor and resolver

The verdict gate was adapted, not copied wholesale. The tuned prompt rules
from the standalone evals carried over: supersession wording does not make a
verdict sufficient, conflict means the same fact with incompatible values,
different facts that combine are sufficient by combination, and
"Custom"/contact-sales pricing is insufficient evidence for a numeric price.
The resolver ranks supersession first, then profile/facts, then
recency/version, and always surfaces the losing source in dual attribution.

Scope is knowledge and memory questions only; casual chat, teaching,
research, code, and security paths are untouched, and ambiguous cases fail
open. The auditor runs on each persona's existing specialist model
(Ember for Nova/Orbit, DeepSeek with zero-data-retention routing for
Orion/Vega/Cosmo), with structured-JSON fallback parsing. A config flag
selects shadow (log verdicts, answers unchanged), enforce (insufficient
abstains, contradictory dual-attributes, sufficient answers with citations),
or off.

Live shadow examples before enforcement:

- A memory question whose facts did not contain the decision was judged
  **insufficient, confidence 0.95** — correct abstention verdict.
- A knowledge question about ambient mode retrieved both an older note
  ("Calm is the default") and a newer superseding note ("Ambient OFF
  everywhere", master kill switch). The auditor judged **contradictory,
  confidence 0.92**, and the answer dual-attributed: current OFF state first,
  older Calm/Lively description shown as superseded. This is the exact
  failure mode the standalone project was built to prevent, caught live.

Enforcement was then enabled by config flag, with rollback to shadow or off
by the same flag.

### Memory recall embeddings

Memory facts received the same treatment: local nomic embeddings, recall
score combining keyword overlap, dense cosine, importance, and age decay,
behind its own shadow/on/off flag. On the recall eval category, top-4 hit
rate held at 5/6 with no regression, and rank-1 accuracy improved
**2/6 → 4/6**.

## Boundaries kept

- **Eclipse** (the sandboxed persona) has zero tools, never triggers
  embedding or auditing, and never receives private facts — regression-tested.
- **Secrets**: secret-denied notes and secret-like facts are never embedded
  and are dropped before any auditor prompt.
- **Ambient mode** stays off under its master kill switch; ambient paths
  never retrieve or audit.
- **Costs**: embeddings are local and free. The auditor adds roughly
  $0.0003–$0.0005 per knowledge/memory question, under a $0.25/day sub-cap
  inside the existing $15/month cloud cap, recorded in the spend ledger
  under its own tier. Added latency is about 1–3 seconds on those questions
  only.

## Engineering notes

Each phase was lab-first with a measured gate, shadow before enforcement,
and a checkpoint before copying to the PC (v18 pre-RAG, v19 RAG complete,
v20 recall phase). Two live bugs were found and fixed with regression tests:
a database write lock held across the embedding call blocked status queries,
and the auditor initially did not trigger on knowledge/memory tool answers.
The Mindspace test suite stands at **556/556 passing**, including hybrid,
fallback, exclusion, auditor, and recall tests.

## Honest caveats

- The hybrid lab numbers used a MiniLM stand-in for nomic-embed-text and a
  fixture subset of the live vault; category deltas are signal, not absolute
  live numbers.
- Auditor accuracy in Mindspace is not yet measured at eval scale. Two live
  shadow verdicts were correct, but that is anecdote, not a benchmark.
- **Week tuning is pending**: normal use for a week, then verdict
  distribution, confidence calibration against spot-checked labels,
  over-abstention and wrong-conflict review, and cost/latency checks before
  any prompt or threshold changes. Tuning decisions will come from those
  logs, not guesses.
- Recall embeddings are still in shadow at time of writing; the flag flip
  waits for shadow diffs to look sane.
