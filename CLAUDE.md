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
done the work. Isolated afterwards, with the three `--ignore`s held constant:
`USE_TF=0` collects **183 tests with no errors in 9s**;
`TRANSFORMERS_NO_TF=1` collects **85 with 9 errors in 110s** — the 110 seconds
being TensorFlow loading, which is the whole point. If you are documenting an
environment fix, set one variable at a time.

(Those two figures read "35 tests" and "none" until they were re-run. 35 was
true of one module rather than the suite; "none" was not true at all. A wrong
number in the paragraph about recording numbers wrongly. And then **163** stood
here for a while, which was true when it was written and was 20 tests stale by
the time a review measured it — the third wrong number in the paragraph about
wrong numbers. `tests/test_documented_counts.py` now collects the suite and
fails if this figure drifts again, because three corrections by hand is enough
evidence that a figure nothing checks does not stay right.)

**The three `--ignore` flags are also not optional.** Those modules fail at
*collection*, and pytest aborts the whole session on a collection error rather
than skipping the file and carrying on — so without the flags the suite runs
zero tests, not 124.

**What does not run on a stock machine**, as measured on 2026-12-31:

| | |
|---|---|
| `test_run_eval.py`, `test_startup_warm.py`, `test_tables.py` | need `img2table`; fail at collection, so must be `--ignore`d or nothing runs |
| 19 further tests | `ModuleNotFoundError` for `img2table` or `doctr`, or the import error those cause in `app.ingest.tables` (measured, 2026-12-31) |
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
| `backend/app/generate/context_budget.py` | prompt assembly: de-duplicates page images, caps them, records the cost |
| `frontend/` | Next.js reader with pixel-level citation overlay |
| `docs/working-with-ai-tools.md` | the toolchain, and the five false claims a review found in two commits |
| `.claude/hooks/` | `results-come-from-runs.py` (PreToolUse), `survive-compaction.py` (PreCompact) |

## What one answer costs

`app/generate/context_budget.py` assembles the prompt's context and images, and
records what went in. It exists because the eleven lines it replaced had two
cheap faults and one apparent fault that is not real.

**The same page was being sent more than once.** Images were appended per
*chunk*, and several chunks can land on one page, so two figures on page 3 put
page 3's image in the payload twice — identical bytes, paid for twice, and the
model shown the same page twice. Measured on the shipped code before the module
existed: 3 retrieved chunks over 2 pages gave 2 images, 1 distinct. Keying by
page fixes it outright.

**Nothing bounded the count.** `retrieve(..., k=5)`, so five figure chunks on
five pages meant five full-page images in one request. `MAX_IMAGES` is 3 — a
bound, not a measurement, there to be changed with evidence.

**Images are not obviously the expensive part, and this is the part to read
before "optimising" anything.** Claude bills an image in 28x28 patches, so one
page at this repo's render settings (`page.get_pixmap()` with no arguments, 72
dpi, 595x842) costs `ceil(595/28) * ceil(842/28)` = **682 visual tokens**. At
roughly four characters to a token that is about **2,730 characters** of text:
a page carrying more than that costs less as an image, a page carrying less
costs more. A text-dense A4 page runs 3,000-3,500 characters, so it sits at or
just past break-even; a figure page with a short caption sits far below it.

So the module does **not** choose between an image and its caption. A flat rule
is wrong in one direction or the other on every document.

This paragraph previously gave a table of "measured" ratios (1.0x and 111x)
built on `pixels / 750` -- a superseded formula -- and on text-side figures
that had no derivation anywhere in the repo. The conclusion survived the
correction; the sourcing did not. It de-duplicates,
caps, and records; the choice needs the question, which retrieval has already
used.

A dropped or de-duplicated page is **still cited**. The citation is how a reader
checks the answer, and suppressing one to save a token would be saving the wrong
thing.

**It fails closed on anything it cannot read.** A chunk with no page, no bbox or
no text, and a page holding no image bytes, are each skipped and counted
(`unreadable_chunks`, `pages_without_image`) rather than turned into an empty
context line, an empty-snippet citation, or a zero-byte image the provider
rejects. The first rewrite of this module did exactly that -- `or ""` and
`or b""` in place of the old `KeyError` -- which converted a 500 into a wrong
answer with a citation attached to it, and a cost record claiming a page it had
not sent. Those defaults were the whole reason this repository keeps an
adversarial reviewer.

`providers.py` now returns the provider's own `usage` alongside the reply
instead of discarding it — both branches used to read the text and drop the rest
of the body, so every request was paid for and none recorded. A provider that
reported nothing gives `None`, not `0`: a zero reads as a free call and averages
into any total as though it had been measured. `answer.py` logs
`answer_spend` with the estimate and the reported figures side by side, so the
estimate can be checked against the bill rather than trusted.

## When the context is about to be compacted

`.claude/hooks/survive-compaction.py` writes the summary's instructions. It
spends that one lever on this repository's own order of fragility: the
ran/read/could-not-check distinction; whether the suite *actually ran* (it needs
`USE_TF=0` and three `--ignore`s, or pytest aborts in collection and runs zero
tests while printing something that reads like a result); **which gate column** a
finding came from, since `gate_cross_modal` behaves unlike the other three; the
provenance of any example refusal string; and whether a quoted number was
re-derived or copied.

It deliberately does not restate the layout or the refusal contract — CLAUDE.md
is read from disk again afterwards. It never blocks.

**Whether it fires at all is now recorded rather than assumed.** `settings.json`
invokes it with `${CLAUDE_PROJECT_DIR}` inside `args`. If that placeholder
arrived unexpanded the path would not exist, python would exit 2, and a
PreCompact failure is not surfaced — the compaction would proceed with no
guidance and every document describing this hook would still describe a working
one. The documentation says placeholders are substituted into each `args`
element and gives an example using exactly this one, which is strong, and is
still reading rather than watching.

So the hook appends one line to `.claude/hooks/last-fired.log` (gitignored) on
every invocation: argv, the working directory, whether `argv[0]` exists, and
whether it still holds a literal `${`. Nothing here can force a compaction, so
the only honest instrument is a record left by the real event. **After the next
compaction, read that file.** An expanded path there is the measurement; an
empty or missing file means the hook never ran. The five sibling repositories
use the same `args` shape, so one line settles it for all of them.

Writing the log never blocks the guidance — driven on five malformed payloads
(`{}`, `null`, an array, non-JSON, and a non-string `custom_instructions`), all
five exit 0 and all five leave a trace.

## Working with the harness itself

`docs/working-with-ai-tools.md` records the five false claims an adversarial
review found in two of this repository's commits, with the commands that refute
each one, and what all five had in common: every one was a *checker that
reported clean*. None crashed. That is the document to read before trusting a
green check here, including the ones added since.

## Git

Stage explicit paths. Never `git add -A`: `eval_sop/results/` and the caches
are easy to sweep up by accident, and a results file committed from a partial
run is indistinguishable from one that finished.
