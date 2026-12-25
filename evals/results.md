# Eval Results

**Run date:** 2026-07-26 · **Model:** gemini-3.1-flash-lite (auditor + generator) ·
**Benchmark:** 23 labeled questions over the authored conflict corpus
(6 clean, 8 conflicting, 5 unanswerable, 4 multi-hop)

## Headline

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

## Update: expanded eval set (not yet live-run)

The labeled set has grown from 23 to 63 questions (18 clean, 18 conflicting,
13 unanswerable, 14 multi-hop) and the corpus gained five documents
(learning/development guide, support policy 2025/2026, data retention v1/v2).
The runner now also records auditor confidence and retrieval recall@k, and
`evals/calibrate.py` reports reliability bins / ECE / abstention thresholds.
The numbers above remain the original 23-question run until the expanded set
is run live with an API key; no expanded-set results are claimed here.

## Reproduce

```bash
python evals/run_evals.py            # audited pipeline (resumes if interrupted)
python evals/run_evals.py --baseline # vanilla RAG
python evals/run_evals.py --fresh    # discard saved progress
```

Raw per-question records: `results_raw.jsonl`, `results_raw_baseline.jsonl` (gitignored).
