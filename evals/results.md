# Eval Results

## Latest: expanded 63-question set, live LLM run 4 (corrected labels + Custom-pricing rule)

**Run date:** 2026-12-25 · **Model:** meta/muse-ember-1.1 via OpenRouter
(auditor + generator) · **Benchmark:** 63 labeled questions over the authored
conflict corpus (18 clean, 18 conflicting, 13 unanswerable, 14 multi-hop),
scored under the corrected labels (see label correction below)

| Metric | Result |
|---|---|
| Verdict accuracy (overall) | **62/63 (98%)** |
| Contradiction detection precision / recall | **1.00 / 1.00** |
| Abstention on unanswerable | **13/13** |
| Over-abstention on answerable | 1/50 |
| Retrieval recall@k | **0.99** (full gold set 49/50; miss: multihop-06) |
| Currency resolution accuracy | **22/22** |

Per-category verdict accuracy: clean 18/18, conflicting 18/18,
multi-hop 13/14, unanswerable 13/13.

The only miss is multihop-06, the known retrieval miss: the office-guide
chunk is not in the retrieved set, so the auditor abstains on a question
whose evidence never arrived. That is a retrieval failure, not an auditor
judgment failure — the optional cross-encoder reranker already measured
fixing it locally (retrieval recall@6 1.00 with reranker, see local results
below). Every other question, including all 22 contradiction-expected
questions and all 13 unanswerable questions, is judged correctly.

### Calibration (run 4 records)

`python evals/calibrate.py` on the run-4 records (63/63 carry auditor
confidence):

| Confidence bin | n | Mean confidence | Actual accuracy |
|---|---|---|---|
| [0.0-0.2) | 0 | — | — |
| [0.2-0.4) | 0 | — | — |
| [0.4-0.6) | 0 | — | — |
| [0.6-0.8) | 2 | 0.71 | 1.00 |
| [0.8-1.0) | 61 | 0.96 | 0.98 |

Expected calibration error: **0.0293** (run 3: 0.0694). Confidence is still
concentrated at the top of the range, but stated confidence now tracks
actual accuracy closely there (0.96 stated vs 0.98 actual). Abstention-
threshold sweep: recommended threshold 0.95 gives accuracy 1.00 at 0.87
coverage (at >=80% coverage).

### Runs 1–4 at a glance

Runs 1–3 were scored under the pre-correction labels; run 4 under the
corrected labels plus the Custom-pricing prompt rule. Run 4 is therefore
not directly comparable to runs 1–3 on multi-hop accuracy, contradiction
precision, currency resolution (scored over 22 gold-current questions in
run 4, 18 before), or retrieval recall (gold source sets for the four
relabeled questions grew) — see the label correction below. Runs 1–3
remain reported exactly as measured; no retroactive rescoring.

| Metric | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---|---|---|---|
| Verdict accuracy (overall) | 53/63 (84%) | 57/63 (90%) | 57/63 (90%) | **62/63 (98%)** |
| clean | 18/18 | 18/18 | 18/18 | 18/18 |
| conflicting | 11/18 | 18/18 | 18/18 | 18/18 |
| multi-hop | 12/14 | 9/14 | 9/14 | 13/14 |
| unanswerable | 12/13 | 12/13 | 12/13 | 13/13 |
| Contradiction precision / recall | 0.92 / 0.61 | 0.82 / 1.00 | 0.82 / 1.00 | **1.00 / 1.00** |
| Abstention on unanswerable | 12/13 | 12/13 | 12/13 | 13/13 |
| Over-abstention on answerable | 1/50 | 1/50 | 1/50 | 1/50 |
| Retrieval recall@k | 0.99 | 0.99 | 0.99 | 0.99 |
| Currency resolution | 11/18 | 18/18 | 18/18 | 22/22 |
| Calibration ECE | — | 0.0484 | 0.0694 | 0.0293 |

What changed between runs: run 2 tuned the auditor prompt for conflict
sensitivity; run 3 added the conflict-vs-combination balance (no verdict
change); run 4 corrected four inconsistent multi-hop labels and added the
"Custom pricing is not a numeric answer" prompt rule, which fixed the
unans-12 miss. The remaining miss (multihop-06) is retrieval, unchanged
across all four runs.

## Expanded 63-question set, live LLM run 3 (after multi-hop balance)

**Run date:** 2026-12-25 · **Model:** meta/muse-ember-1.1 via OpenRouter
(auditor + generator) · **Benchmark:** 63 labeled questions over the authored
conflict corpus (18 clean, 18 conflicting, 13 unanswerable, 14 multi-hop),
scored under the labels as they stood for runs 1–3 (see label correction
below)

| Metric | Result |
|---|---|
| Verdict accuracy (overall) | **57/63 (90%)** |
| Contradiction detection precision / recall | **0.82 / 1.00** |
| Abstention on unanswerable | **12/13** |
| Over-abstention on answerable | 1/50 |
| Retrieval recall@k | **0.99** (full gold set 49/50; miss: multihop-06) |
| Currency resolution accuracy | **18/18** |

Per-category verdict accuracy: clean 18/18, conflicting 18/18,
multi-hop 9/14, unanswerable 12/13 — identical verdicts to run 2. The
conflict-vs-combination balance prompt did not move any verdict on this set.

The six misses, from the raw records:

| Question | Expected → predicted | Confidence | Diagnosis |
|---|---|---|---|---|
| unans-12 | insufficient → sufficient | 0.90 | Enterprise pricing is "Custom" — no starting price is published, but the auditor credited the pricing row as an answer |
| multihop-06 | sufficient → insufficient | 0.90 | Known retrieval miss (office-guide chunk not retrieved) |
| multihop-08 | sufficient → contradictory | 0.98 | Label error, see below |
| multihop-09 | sufficient → contradictory | 0.95 | Label error, see below |
| multihop-11 | sufficient → contradictory | 0.92 | Label error, see below |
| multihop-13 | sufficient → contradictory | 0.95 | Label error, see below |

### Label correction after run 3 (multihop-08/09/11/13)

Four multi-hop scenario questions were labeled "sufficient" because their
gold answers apply the current policy — but retrieval also surfaces the
superseded version of the same fact (retention v1 vs v2, support policy
2025 vs 2026, HR policy v1/v2 vs v3, pricing FY2025 vs FY2026), and under
this project's design incompatible old/current values in the retrieved set
are a "contradictory" verdict with resolver-ranked dual attribution —
exactly how the conflicting category is labeled. The auditor's
"contradictory" verdicts on these four were correct behavior scored against
inconsistent labels. Their `expected_verdict` is now "contradictory", with
the old sources added to `relevant_sources` and `gold_current_source` set
(data-retention-v2, support-policy-2026, hr-policy-v3, pricing-2026).

Runs 1–3 above and below remain reported exactly as measured under the old
labels — no retroactive rescoring. The next run is not directly comparable
on multi-hop accuracy, contradiction precision, currency resolution (now
scored over 22 gold-current questions, not 18), or retrieval recall (gold
source sets for the four questions grew).

Fix applied after this run: the auditor prompt now states that vague
non-answers ("Custom", "contact sales", "quote-based", "varies") are not a
numeric price/limit/date — a starting/per-seat price question whose only
evidence is "Custom" pricing is "insufficient" (the unans-12 failure mode).
Run 4 (top of this file) measured the combined effect of the label
correction and this rule: 62/63, unans-12 fixed.

```bash
python evals/run_evals.py --fresh && python evals/calibrate.py
```

### Calibration (run 3 records)

`python evals/calibrate.py` on the run-3 records (63/63 carry auditor
confidence):

| Confidence bin | n | Mean confidence | Actual accuracy |
|---|---|---|---|---|
| [0.0-0.2) | 0 | — | — |
| [0.2-0.4) | 0 | — | — |
| [0.4-0.6) | 0 | — | — |
| [0.6-0.8) | 2 | 0.71 | 1.00 |
| [0.8-1.0) | 61 | 0.96 | 0.90 |

Expected calibration error: **0.0694** (run 2: 0.0484). Confidence remains
concentrated at the top of the range and slightly overconfident there
(0.96 stated vs 0.90 actual). Abstention-threshold sweep: recommended
threshold 0.95 gives accuracy 0.95 at 0.89 coverage (at >=80% coverage).

## Expanded 63-question set, live LLM run 2 (after conflict tuning)

**Run date:** 2026-12-25 · **Model:** meta/muse-ember-1.1 via OpenRouter
(auditor + generator) · **Benchmark:** 63 labeled questions over the authored
conflict corpus (18 clean, 18 conflicting, 13 unanswerable, 14 multi-hop)

| Metric | Result |
|---|---|
| Verdict accuracy (overall) | **57/63 (90%)** |
| Contradiction detection precision / recall | **0.82 / 1.00** |
| Abstention on unanswerable | **12/13** |
| Over-abstention on answerable | 1/50 |
| Retrieval recall@k | **0.99** (full gold set 49/50; miss: multihop-06) |
| Currency resolution accuracy | **18/18** |

Per-category verdict accuracy:

| Category | Correct |
|---|---|
| clean | 18/18 |
| conflicting | 18/18 |
| multi-hop | 9/14 |
| unanswerable | 12/13 |

### Tuning delta: runs 1–3

Run 2 is the same 63 questions and model after the auditor prompt was tuned
for conflict sensitivity (supersession/replacement wording does not cancel a
conflict; different values/versions for the same fact conflict even when one
is newer; ties break toward "contradictory"). Run 3 adds the
conflict-vs-combination balance prompt; verdicts were identical to run 2.
All three runs are scored under the pre-correction labels (see label
correction above).

| Metric | Run 1 (before tuning) | Run 2 (conflict tuning) | Run 3 (multi-hop balance) |
|---|---|---|---|
| Verdict accuracy (overall) | 53/63 (84%) | **57/63 (90%)** | **57/63 (90%)** |
| clean | 18/18 | 18/18 | 18/18 |
| conflicting | 11/18 | **18/18** | **18/18** |
| multi-hop | 12/14 | 9/14 | 9/14 |
| unanswerable | 12/13 | 12/13 | 12/13 |
| Contradiction precision / recall | 0.92 / 0.61 | 0.82 / **1.00** | 0.82 / **1.00** |
| Abstention on unanswerable | 12/13 | 12/13 | 12/13 |
| Over-abstention on answerable | 1/50 | 1/50 | 1/50 |
| Retrieval recall@k | 0.99 (miss: multihop-06) | 0.99 (miss: multihop-06) | 0.99 (miss: multihop-06) |
| Currency resolution | 11/18 | **18/18** | **18/18** |

**Failure analysis — the tuning worked, and overshot.** Conflict recall went
0.61 → 1.00: every conflicting question is now flagged, and currency
resolution followed (11/18 → 18/18) because the resolver finally sees every
conflict. The cost is visible in the other direction: precision fell
0.92 → 0.82 and multi-hop dropped 12/14 → 9/14. The auditor now sometimes
flags chunks that merely carry different numbers or rules as contradictory
when they are actually different facts that compose (a budget cap plus an
approval threshold, a rate times a headcount, a policy plus its exception).
Run 3's per-question records later showed four of the five multi-hop misses
were label errors rather than auditor overshoot (see label correction
above); the balance prompt changed no verdicts.
Retrieval (0.99, same single miss) and abstention (12/13, over-abstention
1/50) were unchanged, so the movement is purely auditor judgment at the
conflict/combination boundary.

### Calibration (run 2 records)

`python evals/calibrate.py` on the run-2 records (63/63 carry auditor
confidence):

| Confidence bin | n | Mean confidence | Actual accuracy |
|---|---|---|---|---|
| [0.0-0.2) | 0 | — | — |
| [0.2-0.4) | 0 | — | — |
| [0.4-0.6) | 0 | — | — |
| [0.6-0.8) | 3 | 0.70 | 0.67 |
| [0.8-1.0) | 60 | 0.97 | 0.92 |

Expected calibration error: **0.0484**. Confidence is concentrated at the top
of the range and slightly overconfident there (0.97 stated vs 0.92 actual),
but overall calibration is good. Abstention-threshold sweep: recommended
threshold 0.95 gives accuracy 0.93 at 0.89 coverage (at >=80% coverage);
thresholds 0.75–0.85 give 0.92 accuracy at 0.95 coverage.

Fix applied after this run: the auditor prompt now balances the conflict
rules with an explicit conflict-vs-combination test — a conflict requires
the same fact/attribute, same scope, incompatible values ("could both claims
be true simultaneously?"); different facts that combine (rate x headcount,
budget cap + approval threshold, policy + narrower exception) are
"sufficient" by combination, and a numeric difference alone is not a
conflict when the numbers measure different quantities, units, or scopes.
The supersession conflict rule is unchanged. Run 3 measured the delta:
verdicts identical to run 2 (57/63), ECE 0.0694 — see the run-3 section at
the top of this file.

```bash
python evals/run_evals.py --fresh && python evals/calibrate.py
```

## Historical: original 23-question run

**Run date:** 2026-07-26 · **Model:** gemini-3.1-flash-lite (auditor + generator) ·
**Benchmark:** 23 labeled questions over the authored conflict corpus
(6 clean, 8 conflicting, 5 unanswerable, 4 multi-hop)

### Headline

| Metric | Vanilla RAG | Evidence Auditor |
|---|---|---|---|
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
|---|---|---|---|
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
63-question results and calibration at the top of this file.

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
