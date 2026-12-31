---
name: check-a-published-number
description: Recompute a number in README.md or RESULTS.md from the file in eval_sop/results/ that produced it, before changing it, citing it, or carrying it forward. Use whenever a figure in the prose is about to be written, edited, repeated in a summary, or quoted somewhere else.
---

# Check a published number

Every number in this repo's prose is a claim about a file in
`eval_sop/results/`. The claim and the file drift. This is the procedure for
not letting them.

## Why this exists

A paragraph in `RESULTS.md` said 32 of 435 replies went unrefused — except it
said **31**, and **3 answerable** where the data says **4**. Its own breakdown
listed variants adding to 32 against its stated total of 31, so the document
contradicted itself on one line. It stood for two months and was quoted onward.
Nothing caught it because nothing recomputed it; every reader, including the
author, took the sentence as the measurement.

The reply the count had missed was `"NotINDOCUMENTS"` — the one variant with
no separator between the words. That is the shape of the thing: the case your
summary drops is the case your fix would also drop.

## The procedure

1. **Name the source file before you touch the number.** Not "the eval", not
   "the results" — the path. `eval_sop/results/gate_scores.json`,
   `generation_llama3.2_latest_T0.7.jsonl`. If you cannot name it, you are not
   checking a number, you are repeating one.
2. **Recompute it from that file**, in a few lines, now. Read the records and
   count. Do not read another document that states the number.
3. **Check the breakdown against the total.** The off-by-one above was visible
   without any data at all: the parts did not sum to the whole. Add up every
   split the sentence gives.
4. **Check the denominator is the one you think.** `gate_scores.json` has 189
   records; the refusal analysis uses 145; the generation run has 756 records
   across four arms, only 435 of which are the RAG arm. A number is wrong as
   often by the wrong denominator as by the wrong count.
5. **Use the shipped code, not a copy of it.** `repro_findings.py` tested the
   sentinel rule by re-typing `c.strip() == a._NOT_IN_DOCUMENTS` instead of
   calling the function. That probe cannot notice the function changing. Import
   the real predicate.
6. **If it disagrees, the file wins** — then find out why the prose differed,
   and say so in the correction rather than silently replacing the figure.
7. **Write the correction dated and next to the old number.** Recorded figures
   describe the run that produced them. Do not rewrite history to match new
   code; add a dated note saying what changed and when.

## When a number cannot be recomputed here

Say so, in those words. `04_generation.py` and `06_nli_ragtruth.py` call a
model and cost time or money, and much of the OCR and table stack does not
install on a stock machine. "I read the committed result and it is internally
consistent" is a fine thing to report. "Verified" is not, unless you ran it.

## What done looks like

The number in the prose, the number you computed, and the path you computed it
from — all three in your message. If you are changing a number, the old value
and the reason it was wrong as well.
