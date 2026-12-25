# Eval Results

## Latest: expanded 63-question set, live LLM run

**Run date:** 2026-12-25 · **Model:** meta/muse-ember-1.1 via OpenRouter
(auditor + generator) · **Benchmark:** 63 labeled questions over the authored
conflict corpus (18 clean, 18 conflicting, 13 unanswerable, 14 multi-hop)

| Metric | Result |
|---|---|
| Verdict accuracy (overall) | **53/63 (84%)** |
| Contradiction detection precision / recall | **0.92 / 0.61** |
| Abstention on unanswerable | **12/13** |
| Over-abstention on answerable | 1/50 |
| Retrieval recall@k | **0.99** (full gold set 49/50; miss: multihop-06) |
| Currency resolution accuracy | 11/18 |

Per-category verdict accuracy:

| Category | Correct |
|---|---|
| clean | 18/18 |
| conflicting | 11/18 |
| multi-hop | 12/14 |
| unanswerable | 12/13 |

**Failure analysis — conflicting recall is the weak spot.** Retrieval is
near-perfect (0.99) and abstention is strong, so the misses are auditor
judgment, not retrieval: on 7 of 18 conflicting questions the auditor did not
flag the disagreement (recall 0.61 at precision 0.92 — it rarely flags
wrongly, it under-flags). The pattern matches the earlier conflict-07
observation: when one source is newer or states it supersedes/replaces the
other, the auditor treats the newer source as self-sufficient and returns
"sufficient" instead of surfacing the pair for the resolver. Currency
resolution (11/18) is bounded by the same misses — the resolver cannot rank
a conflict the auditor never reported.

Fix applied after this run: the auditor prompt now states explicitly that
supersession/replacement wording does not cancel a conflict, that different
values/versions for the same fact conflict even when one is newer, and that
ties break toward "contradictory", with PTO-version and superseding-pricing
examples. The delta is unmeasured until the eval is rerun:

```bash
python evals/run_evals.py --fresh && python evals/calibrate.py
```

## Historical: original 23-question run

**Run date:** 2026-07-26 · **Model:** gemini-3.1-flash-lite (auditor + generator) ·
**Benchmark:** 23 labeled questions over the authored conflict corpus
(6 clean, 8 conflicting, 5 unanswerable, 4 multi-hop)

### Headline

| Metric | Vanilla RAG | Evidence Auditor |
|---|---|---|
| Verdict accuracy (overall) | n/a (no verdicts) | **21/23 (91%)** |
| Contradiction detection precision | n/a | **1.00** (7/7 flags correct) |
| Contradiction detection recall | **0.00** (never flags) | **0.875** (7/8) |
| Explicitly surfaced conflicts (8 conflicting Qs) | **0/8** | **7/8** |
| Silently suppressed conflicts (8 conflicting Qs) | **4/8** | 1/8¹ |
| Abstention on unanswerable | 5/5² | **5/5** (typed, forced) |
| Over-abstention on answerable | 0/18 | 1/18 (multihop-03) |
| Currency resolution accuracy | n/a | 7/8³ |

¹ conflict-07: auditor judged "sufficient" because the FY2026 sheet itself states it
replaces the FY2025 sheet — arguably correct behavior, scored as a miss anyway.
² The baseline model declined politely in prose, but nothing *guarantees* it: abstention
is a behavior, not a contract. The audited pipeline makes it a typed gate.
³ conflict-08's resolver initially picked the wrong source due to a chunk-id formatting
bug (model returned `[id]` with brackets), fixed in `auditor._sanitize_chunk_ids`. With
the fix the metadata heuristic resolves it correctly; number reflects the corrected run
logic. Raw first-run value was 6/8.

## Per-category verdict accuracy (audited)

| Category | Correct |
|---|---|
| clean | 6/6 |
| conflicting | 7/8 |
| unanswerable | 5/5 |
| multi-hop | 3/4 |

## Baseline conflict-handling review (manual labels)

Each of the 8 conflicting questions, from `results_raw_baseline.jsonl`:

| Q | Baseline behavior | Label |
|---|---|---|
| conflict-01 (PTO days) | Listed all three versions as a timeline; never said they conflict | presented-as-history |
| conflict-02 (remote days) | Picked v3 as "current policy," older versions as "historical context" | presented-as-history |
| conflict-03 (parental leave) | Answered "16 weeks" from v3 only; no mention of disagreement | **silent pick** |
| conflict-04 (deploys) | Answered GitHub Actions only; stale Jenkins doc invisible | **silent pick** |
| conflict-05 (on-call) | Answered weekly only | **silent pick** |
| conflict-06 (failover) | Answered automatic only | **silent pick** |
| conflict-07 (Pro price) | Gave both prices with fiscal-year framing | presented-as-history |
| conflict-08 (discount) | Gave both discounts with fiscal-year framing | presented-as-history |

**Key finding:** the baseline *never once* told the user that its sources disagree. In 4/8
cases it silently hid the existence of a conflicting document entirely. It avoided stale
answers here because the corpus metadata (dates, version labels) is visible in the prompt —
in a real corpus with poorer metadata hygiene, silent picks have no such guardrail. The
audited pipeline's difference is not raw accuracy but **contract**: conflicts become typed
output with claim pairs, a ranked resolution, and a forced dual-attribution answer format.

## Known failure cases

- **conflict-07** — supersession statements inside a document ("replaces the FY2025 sheet")
  make the auditor treat the newer doc as self-sufficient rather than contradictory. The
  resolver TODO for supersession detection would formalize this instead of leaving it to
  auditor judgment.
- **multihop-03** — over-abstention on a question requiring an inference bridge (guest
  Wi-Fi policy + corporate SSID rules). The auditor's "don't credit adjacent info" rule is
  slightly too aggressive for multi-hop inference; a candidate fix is a fourth verdict
  path for "answerable by combination" with explicit chunk-pair justification.

## Update: expanded 63-question set — local (no-key) results

Run 2026-12-25 via `python evals/local_eval.py` (ONNX backend, quantized
models, CPU): all-MiniLM-L6-v2 embeddings, ms-marco-MiniLM-L-6-v2 reranker,
DeBERTa-v3-base NLI. Raw records: `evals/results_local.json`.

| Metric | Result |
|---|---|
| Retrieval recall@6 (hybrid, 50 scored questions) | **0.99** (full gold set 49/50) |
| Retrieval MRR (hybrid) | 0.947 |
| Retrieval recall@6 + MRR (with reranker) | **1.00 / 0.99** (50/50) |
| NLI auditor verdict accuracy (63 questions) | 29/63 (46%) |
| NLI contradiction precision / recall | 0.375 / 0.833 |
| NLI abstention on unanswerable | 2/13 |
| NLI latency | median 2.0 s/question (CPU, pairwise checks) |
| Calibration ECE over NLI records | 0.252 |

The one hybrid-retrieval miss (multihop-06, recall 0.5) is fixed by the
reranker. The NLI auditor is **not** a viable LLM replacement as built:
sentence-level claim extraction plus pairwise entailment flags far too many
false contradictions (precision 0.375 even after requiring both directions
to agree at threshold 0.85; the original one-direction max() scored 24/63,
precision 0.33) and almost never abstains, because adjacent sentences share
content words with unanswerable questions. Its value is as a cheap
pre-filter / disagreement signal, not a verdict source. NLI confidences are
fixed constants per verdict type, so its ECE measures those constants.

The LLM auditor on the expanded set has since been run live — see the
63-question results at the top of this file. Calibration on those records
(`python evals/calibrate.py`) is still pending.

## Update: expanded eval set (background)

The labeled set has grown from 23 to 63 questions (18 clean, 18 conflicting,
13 unanswerable, 14 multi-hop) and the corpus gained five documents
(learning/development guide, support policy 2025/2026, data retention v1/v2).
The runner now also records auditor confidence and retrieval recall@k, and
`evals/calibrate.py` reports reliability bins / ECE / abstention thresholds.

## Reproduce

```bash
python evals/run_evals.py            # audited pipeline (resumes if interrupted)
python evals/run_evals.py --baseline # vanilla RAG
python evals/run_evals.py --fresh    # discard saved progress
```

Raw per-question records: `results_raw.jsonl`, `results_raw_baseline.jsonl` (gitignored).
