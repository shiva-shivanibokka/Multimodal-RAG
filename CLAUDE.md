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
  answers — and because each was one short sentence, the NLI gate scored all 32
  as *entailed* (30 at P=0.748, one at 0.743, one at 0.516) and attached a page
  citation to each. The checker did not miss the problem; it certified it.
  Fixed 2026-12-31.
* **A published number no reader could have checked.** The paragraph reporting
  that defect said 31 replies and 3 answerable where the data says 32 and 4. It
  stood for two months, and it was *internally consistent* the whole time —
  30 + 1 = 31, 3 + 28 = 31 — so proof-reading it could never have found the
  error. Only recomputing it from the JSONL could, and nothing did. The cause
  was a second copy of the refusal test inside `05_analyze_generation.py`,
  which missed the one reply written `NotINDOCUMENTS`. A probe that
  reimplements the thing it measures cannot notice that thing change.
* **A threshold below its own data, in three modes out of four.**
  `retrieval_min_score = 0.25` sits under the lowest score dense, hybrid and
  caption-baseline retrieval have ever produced (0.420 across 189 questions),
  so in those three the gate refuses nothing and whatever accuracy it reports
  is the class balance. The README once called this "calibrated refusal". In
  `cross_modal` the same threshold is applied to CLIP scores, which live on a
  different scale (0.221–0.377), and there it fires on 46 of 189 — so one
  constant is doing two different jobs, and "the gate never fires" is true of
  the modes most people run and false of the fourth.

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
  assertion and leaves no way to tell which is which. A hook blocks the obvious
  routes — the Edit and Write tools, and the shell's mutating forms aimed at
  that directory — but a shell can write anywhere and the hook does not pretend
  to catch every phrasing. Treat it as a speed bump; the rule is the guarantee.
* **Numbers already recorded are history.** `RESULTS.md` figures describe the
  run that produced them. When the code changes, add a dated correction next to
  the old figure; do not rewrite the old figure to match new code.
* Split the task into components, write the list down, build one at a time.
* **Review each component adversarially before moving on.** Read it as someone
  trying to break it. In this repo, measuring has caught what reading could not
  — the 32 replies, the 0.420 floor, the off-by-one — so measure where you can.

## Running it

```bash
# backend tests -- the three --ignore flags are required, see below
cd backend && USE_TF=0 python -m pytest -q \
  --ignore=tests/test_run_eval.py \
  --ignore=tests/test_startup_warm.py \
  --ignore=tests/test_tables.py
# one file
cd backend && USE_TF=0 python -m pytest tests/test_answer.py -q
# frontend
cd frontend && npm test
# the eval, in order; 00-02 ingest and score, 03 refusal, 04-05 generation,
# 06 NLI against RAGTruth, 07-08 plots and sensitivity
python eval_sop/03_refusal.py
```

**`USE_TF=0` is not optional.** Without it `transformers` imports TensorFlow,
which fails on a binary-incompatible numpy with `numpy.dtype size changed`.
The error names h5py and looks nothing like the cause.

The variable is `USE_TF`, which is what `transformers` actually reads. This
file said `TRANSFORMERS_NO_TF=1` until 2026-12-31, which does nothing at all:
it was written down after a run that set both, without checking which one had
done the work. Isolated afterwards — `USE_TF=0` alone collects 35 tests,
`TRANSFORMERS_NO_TF=1` alone collects none. If you are documenting an
environment fix, set one variable at a time.

**The three `--ignore` flags are also not optional.** Those modules fail at
*collection*, and pytest aborts the whole session on a collection error rather
than skipping the file and carrying on — so without the flags the suite runs
zero tests, not 124.

**What does not run on a stock machine**, as measured on 2026-12-31:

| | |
|---|---|
| `test_run_eval.py`, `test_startup_warm.py`, `test_tables.py` | need `img2table`; fail at collection, so must be `--ignore`d or nothing runs |
| 19 further tests | need poppler and the OCR stack, or download CLIP weights |
| everything else | 124 pass, with the flags above |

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
