---
name: run-the-suite
description: Run the backend tests, the frontend tests, or a stage of the eval, with the environment flags this repo needs and the list of failures that are already there. Use before trusting any test result, and whenever a run fails in a way that looks unrelated to the change.
---

# Run the suite

## Backend

```bash
cd backend && USE_TF=0 python -m pytest -q \
  --ignore=tests/test_run_eval.py \
  --ignore=tests/test_startup_warm.py \
  --ignore=tests/test_tables.py
```

Both parts matter. Without `USE_TF=0` nothing imports; without the three
`--ignore` flags the suite runs **zero** tests, because those modules fail at
collection and pytest aborts the session on a collection error rather than
skipping the file. A bare `python -m pytest -q` does not produce the baseline
below — it produces `3 errors during collection / Interrupted`.

**`USE_TF=0` is not optional.** Without it, `transformers` imports
TensorFlow on the way to `sentence_transformers`, which dies on a
binary-incompatible numpy:

```
ValueError: numpy.dtype size changed, may indicate binary incompatibility.
```

The traceback is forty lines deep and names h5py, keras and feature_column. It
looks like a broken repo. It is a broken environment, and the flag steps around
it.

**The variable is `USE_TF`, not `TRANSFORMERS_NO_TF`.** This file said the
latter until 2026-12-31. `transformers` never reads it, so the documented
command hit the exact traceback this section promises to prevent. It was
written down after a run that set both variables, without isolating which one
mattered. Measured afterwards, three `--ignore`s held constant: `USE_TF=0`
collects **163 tests, 0 errors, 16s**; `TRANSFORMERS_NO_TF=1` collects **85
tests, 9 errors, 110s** (TensorFlow loading). Those numbers themselves read
"35" and "none" until they were re-run against the suite rather than one
module. When you record an environment fix,
set one thing at a time and verify it alone — a fix you cannot attribute is a
guess you will publish.

If collection fails with `No module named 'tests.fixtures'`, check that
`backend/tests/__init__.py` exists. Anaconda ships its own `tests` package in
site-packages, and without that file it shadows this one.

## Get the baseline before you blame your diff

Measured 2026-12-31 on a stock Anaconda environment:

| | |
|---|---|
| pass | 124 |
| fail | 19 |
| cannot collect | `test_run_eval.py`, `test_startup_warm.py`, `test_tables.py` (need `img2table`) |

The 19 need poppler, the OCR stack, or downloaded CLIP weights. They fail
identically with and without your change. Twice now a failure read as "I broke
it" and was the environment, so run the baseline:

```bash
git stash && cd backend && USE_TF=0 python -m pytest -q \
  --ignore=tests/test_run_eval.py --ignore=tests/test_startup_warm.py --ignore=tests/test_tables.py; cd .. ; git stash pop
```

Use `;` before the restore, not `&&` — with `&&`, a failing test run leaves
your work stashed.

To skip the three uncollectable modules:

```bash
cd backend && USE_TF=0 python -m pytest -q \
  --ignore=tests/test_run_eval.py \
  --ignore=tests/test_startup_warm.py \
  --ignore=tests/test_tables.py
```

## Frontend

```bash
cd frontend && npm test     # node --test lib/**/*.test.mts
```

## The eval

Numbered, run in order: `00_ingest` → `01_build_gold` → `02_retrieval` →
`03_refusal` → `04_generation` → `05_analyze_generation` → `06_nli_ragtruth` →
`07_plot` → `08_sensitivity`. `common.py` is shared; output lands in
`eval_sop/results/`.

**`04_generation.py` and `06_nli_ragtruth.py` call a model and cost time or
money.** Do not run them to check an unrelated edit. `02`, `03`, `07` and `08`
read committed results and are free.

Results files are written by these scripts and never by hand; a hook blocks
editing them.

## Proving a test can fail

A test added with a fix is not evidence until you have seen it fail. Revert the
fix, run it, watch it fail, restore, run it again:

```bash
cp the_file.py /tmp/keep.py && git checkout -- the_file.py
cd backend && USE_TF=0 python -m pytest tests/test_x.py -q
cd .. ; cp /tmp/keep.py the_file.py ; cmp -s /tmp/keep.py the_file.py && echo restored
```

`;` before the restore, and `cmp -s` after it. Then `git status --porcelain`.
