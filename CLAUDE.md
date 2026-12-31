# Working on Multimodal-RAG with Claude Code

The product's claim is on the tin: **don't trust the LLM, verify it.** Answers
are checked against retrieved evidence before a reader sees them, and the
citations point at the pixels. That claim is the thing to protect. Everything
below exists because this repo has already broken it in ways nobody noticed.

## What broke here before, so you know what to watch

* **The gate that stamped a refusal as verified.** `answer.py` decided a reply
  was a refusal with `text.strip() == "NOT_IN_DOCUMENTS"`. The model was told
  to reply with that exactly and mostly did not: of 435 recorded replies, 115
  carried the token and only 6 carried it exactly. Of the 109 variants, 77
  happened to be caught downstream and 32 went back to the reader as
  answers — and because each was one short sentence, the NLI gate scored every
  one of the 32 as *entailed* at P around 0.748 and attached a page citation.
  The checker did not miss the problem; it certified it. Fixed 2026-12-31.
* **A published number that disagreed with itself.** The paragraph reporting
  that defect said 31 replies, listed a breakdown adding to 32, and undercounted
  the answerable cases by one. It stood for two months. Nothing caught it
  because nothing recomputed it.
* **A threshold below its own data.** `retrieval_min_score = 0.25` sits under
  the lowest observed score (0.420), so the gate refuses nothing and whatever
  accuracy it reports is the class balance. The README once called this
  "calibrated refusal".

The pattern in all three: **the failure arrived looking clean.** A gate that
passes everything, a verifier that endorses the sentinel, a number that reads
as measured. Prefer a check that can fail loudly over one that reports success.

## Rules

* **A gate fails closed.** If a check cannot tell, it refuses. Refusing a good
  answer costs a retry and the reader sees it; serving a bad one is silent and
  wears the badge this product sells.
* **Every published number traces to a file in `eval_sop/results/`.** Before
  you change a number in `README.md` or `RESULTS.md`, recompute it from the
  JSON or JSONL it came from. Before you add one, say which file it came from.
  Do not carry a number forward because the previous draft had it.
* **Say which claims you ran and which you only read.** Much of this suite
  cannot run on a stock machine (see below), so plenty here gets read rather
  than executed. "I ran it and saw it" and "I read it and it looks right" are
  different kinds of claim, and only one is evidence.
* **Results files are written by runs, not by hand.** Anything under
  `eval_sop/results/` is output. Editing it by hand turns a measurement into an
  assertion and leaves no way to tell which is which. A hook blocks this.
* **Numbers already recorded are history.** `RESULTS.md` figures describe the
  run that produced them. When the code changes, add a dated correction next to
  the old figure; do not rewrite the old figure to match new code.
* Split the task into components, write the list down, build one at a time.
* **Review each component adversarially before moving on.** Read it as someone
  trying to break it. In this repo, measuring has caught what reading could not
  — the 32 replies, the 0.420 floor, the off-by-one — so measure where you can.

## Running it

```bash
# backend tests
cd backend && TRANSFORMERS_NO_TF=1 python -m pytest -q
# one file
cd backend && TRANSFORMERS_NO_TF=1 python -m pytest tests/test_answer.py -q
# frontend
cd frontend && npm test
# the eval, in order; 00-02 ingest and score, 03 refusal, 04-05 generation,
# 06 NLI against RAGTruth, 07-08 plots and sensitivity
python eval_sop/03_refusal.py
```

**`TRANSFORMERS_NO_TF=1` is not optional.** Without it `transformers` imports
TensorFlow, which fails on a binary-incompatible numpy with
`numpy.dtype size changed`. The error names h5py and looks nothing like the
cause.

**What does not run on a stock machine**, as measured on 2026-12-31:

| | |
|---|---|
| `test_run_eval.py`, `test_startup_warm.py`, `test_tables.py` | need `img2table`; fail at collection |
| 19 further tests | need poppler and the OCR stack, or download CLIP weights |
| everything else | 116 pass |

Those 19 fail identically before and after a change. Get the baseline before
you blame your diff — twice now a "broken by my edit" turned out to be the
environment.

The generation and NLI stages call a model and cost time or money. Do not run
`04_generation.py` or `06_nli_ragtruth.py` to check an unrelated edit.

## Layout

| | |
|---|---|
| `backend/app/generate/answer.py` | retrieve, gate, generate, cite. The refusal path lives here |
| `backend/app/verify/nli.py` | the claim-level entailment check — the product's promise |
| `backend/app/retrieve/hybrid.py` | dense + BM25, optional reranker |
| `backend/app/config.py` | `retrieval_min_score`, the threshold with no teeth |
| `eval_sop/` | the numbered evaluation, `common.py` shared, `results/` its output |
| `frontend/` | Next.js reader with pixel-level citation overlay |

## Git

Stage explicit paths. Never `git add -A`: `eval_sop/results/` and the caches
are easy to sweep up by accident, and a results file committed from a partial
run is indistinguishable from one that finished.
