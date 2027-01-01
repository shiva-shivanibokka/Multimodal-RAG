# Five claims that were wrong at once, and what they had in common

Notes for the next engineer working on this repository with an AI coding tool,
and for anyone reviewing work produced with one.

## The toolchain

The FastAPI backend and the React frontend are both worked on in **VS Code**,
with **Claude Code** driving multi-file changes from the terminal. `CLAUDE.md`
at the project root is the instruction file. `.claude/` holds the parts that do
not depend on anyone reading anything:

| path | what it is | why it is not a document |
|---|---|---|
| `hooks/results-come-from-runs.py` | PreToolUse, blocks a hand-written `eval_sop/results/` file | a results file edited by hand is indistinguishable from one a run produced |
| `hooks/survive-compaction.py` | PreCompact, aims the summary | the summary is the only thing carried across the boundary |
| `skills/run-the-suite/SKILL.md` | how to run the tests here | `USE_TF=0` plus three `--ignore`s, or pytest runs nothing |
| `skills/check-a-published-number/SKILL.md` | re-derive before quoting | every number in `RESULTS.md` has a command |
| `agents/can-this-check-fail.md` | a reviewer that tries to make a guard go red | a guard only run against good input is a line in a test file |

The sibling `inline-fim` plugin targets JetBrains IDEs, but it is written in
VS Code too: the only JetBrains IDE involved there is the sandbox IntelliJ that
`./gradlew runIde` downloads and launches to exercise the plugin. No JetBrains
IDE is used as an editor, on that repo or this one.
**Copilot is not used here.** It is named only because the question comes up;
padding a tool list is its own kind of unreproducible claim.

---

## The episode worth the whole document

On 2026-12-30 an adversarial review of two commits in this repository found
**five false claims**, all of them mine, all written with specific detail. Each
was verified independently before being acted on. They are listed here with the
commands, because the pattern underneath them is the useful part.

### 1. An environment variable that does nothing

Three documents said `TRANSFORMERS_NO_TF=1` was required to run the suite. The
variable is **`USE_TF`**. Isolated by running each alone:

Collection, with the three `--ignore` flags held constant, from `backend/`:

| | collected | errors |
|---|---|---|
| `USE_TF=0` | **183** | 0 |
| `TRANSFORMERS_NO_TF=1` | 85 | **9** |

All nine errors are `ValueError: numpy.dtype size changed, may indicate binary
incompatibility` -- a numpy ABI mismatch, surfaced while importing the
TensorFlow path that `USE_TF=0` suppresses.

An earlier version of this table carried a timing column (16s against 110s) and
said "the 110 seconds is itself the evidence: with `USE_TF` unset, TensorFlow
loads." Both halves were wrong to state as fact. The timings do not reproduce
-- three runs gave 110s, 58s and 50s depending on what was warm -- so they are
not evidence of anything, and "TensorFlow loads" was a mechanism **inferred**
from slowness plus errors, not what the output says. The output says numpy. The
inference may well be right; it had not been checked, and it was written in the
same sentence as the word "evidence".

The root cause is the interesting bit: the measurement had been taken with
**both** variables set, and the wrong one written down. Nothing was fabricated
and the command in the document did not work. A run that passes tells you the
conjunction of everything you changed; it does not tell you which part carried
it, and the only way to find out is to take things away one at a time.

The same line was missing its three `--ignore` flags. Without them a real run
ends `Interrupted: 3 errors during collection` and **runs zero tests** while
printing something that reads like a result:

```bash
cd backend && USE_TF=0 python -m pytest -q
#   ERROR tests/test_startup_warm.py
#   ERROR tests/test_tables.py
#   Interrupted: 3 errors during collection
```

> **This table was wrong when first written, in this document, in the section
> about getting measurements wrong.** It said `USE_TF=0` collected 35 and the
> other variable collected none. 35 was true of a narrower run — one module,
> not the suite — and got recorded as the suite's figure; "no tests collected"
> was simply not what happens. The numbers above were then re-run to produce
> this table. The first attempt at re-running them used `--collect-only`, which
> cannot show the "runs zero tests" behaviour at all, because collection is
> exactly the step that succeeds. Three instruments, three different answers to
> what looked like one question.

### 2. A number that contradicted itself, except it did not

Five places — `CLAUDE.md`, a `SKILL.md`, `RESULTS.md` and two commit messages —
said an earlier paragraph had contradicted itself. The paragraph read "31 ...
3 answerable and 28 OOD. Of these, 30 were exactly X and 1 was Y."

```
30 + 1 = 31    3 + 28 = 31
```

Internally consistent in both splits. I had not only asserted the
contradiction, I had built a step of `check-a-published-number` on the premise
that proof-reading would have caught the bug. **It would not have.** The skill
was teaching a method using an example where the method does not work.

### 3. A finding about one column, written about four

"The NLI gate refuses nothing" was true of the column I read. Measured across
all four:

| column | min score | rows below 0.25 |
|---|---|---|
| `gate_dense` | 0.4204 | 0 of 189 |
| `gate_hybrid` | 0.4204 | 0 of 189 |
| `gate_caption_baseline` | 0.4204 | 0 of 189 |
| **`gate_cross_modal`** | **0.2210** | **46 of 189** |

Re-derive it, which is free and reads only committed data:

```bash
python -c "
import json, collections
rows = json.load(open('eval_sop/results/gate_scores.json'))
cols = collections.defaultdict(list)
for r in rows:
    for k, v in r.items():
        if k.startswith('gate_'): cols[k].append(v)
for k in sorted(cols):
    v = cols[k]
    print(k, len(v), round(min(v), 4), sum(1 for x in v if x < 0.25))
"
```

The generalisation was written into `agents/can-this-check-fail.md` — whose own
step 1 says to read every column.

### 4. The fix failed open

The repair for a refusal-detection bug bounded the match at 80 characters,
fitted to 115 observed replies that were all 14–17 characters long. The
reviewer's hedged refusals at 81, 89 and 94 characters were served to the user
**as cited answers**. A bound fitted to the data you have is a bound against
the data you have seen.

The replacement asks what *kind* of string matched rather than how long it was,
and needed a third test after measurement: `NotINDOCUMENTS` — mixed case, no
separator — was the one reply of 115 that the first two tests missed, and the
same reply that had made the original count read 31 instead of 32.

### 5. A mutation test that silently did nothing

To prove a new guard could fail, I planted a defect and ran the suite: **3
failed, 40 passed**. The planting script had raised `ValueError: substring not
found` before writing anything. The file was never mutated. The run proved
nothing, and looked exactly like a run that proved something.

---

## What the five had in common

Not one of them was a crash. Every single one was a **checker that reported
clean**:

- the documented command *ran* and produced output
- the number *was* consistent, so no check fired
- the gate *did* score every row, and the column read *did* pass
- the length bound *did* match every example it was shown
- the mutation test *did* run, and did print a pass count

In every case the log said the check had happened. That is the one piece of
evidence which cannot distinguish a check that works from a check that cannot
fail. A green check nobody can tell apart from a check that never ran is worse
than no check, because now there is a record saying it happened.

Hence `agents/can-this-check-fail.md`, and hence the rule that every guard in
this repository is **shown red on bad input and green on good input** before it
is believed. Not argued to be correct. Shown.

---

## 2026-12-31 — the ratio I was sure about was wrong by 100x

While adding per-answer cost accounting, I was about to write that a page image
costs far more than its text and that sending captions instead is a free win.
So I computed the image side first, at this repo's render settings
(`page.get_pixmap()` with no arguments, so 72 dpi, 595x842). Claude bills an
image in 28x28-pixel patches:

```
ceil(595/28) * ceil(842/28)  =  22 * 31  =  682 visual tokens
```

That much is exact. The useful form of the comparison is the break-even: at
roughly four characters to a token, 682 tokens is about **2,730 characters**.
A page carrying more than that costs less as an image; a page carrying less
costs more. A text-dense A4 page runs 3,000-3,500 characters, so it sits at or
just past break-even and the image is roughly free relative to its own text,
layout included. A figure page whose only text is a caption sits two orders of
magnitude below: the image is the expensive part, and the only part that
answers the question.

**This section was itself wrong twice over, and an adversarial review found
both.** It gave a table reading "667 tokens vs ~660 tokens of text = 1.0x" and
"vs ~6 tokens of caption = 111x", and called both *measured*:

- `pixels / 750` is the older published estimate. The current one is the patch
  formula above, which puts the page at 682, not 667.
- Worse: **~660 and ~6 were never derived from anything.** There is no PDF in
  this repository they could have come from, no command behind them, and no
  fixture. They were plausible numbers for a page nobody had opened -- written
  into the document about recording numbers you did not isolate, in a repo
  whose `check-a-published-number` skill requires a command behind every
  published figure.

The conclusion survived the correction, which is the uncomfortable part: a
wrong number that agrees with the right answer draws no attention at all.

So `app/generate/context_budget.py` does **not** choose between an image and its
caption. It de-duplicates, caps, and records. The flat rule I was about to
write would have been wrong in one direction or the other on every document,
and I would have had a plausible paragraph explaining why it was right.

What it did find, measured on the shipped code before the module existed: the
same page image was being sent **twice** when two chunks landed on one page.
Three retrieved chunks over two pages produced two images, one distinct —
identical bytes, paid for twice, and the model shown the same page twice. That
one has no trade-off to weigh, which is how you can tell it apart from the
caption question.

Two probes in that session were themselves broken, and both looked like
findings:

- every synthetic page rendered to **identical bytes**, so "distinct images"
  read 1 for five different pages — the fixture manufacturing the duplication
  it was testing for;
- a `tail -3` on a 15-minute test run **cut the failure list**, leaving two
  failures visible out of nine and a summary line that disagreed with them.

Neither was the code. Both would have been written down as results.

---

## The same review: four silent defaults I wrote while fixing a silent default

The module above replaced a loop that did `chunk["text"]` and
`page["image_png"]`. Those raise `KeyError` on malformed input, which is a 500:
loud, logged, and obviously broken. I replaced them with `chunk.get("text") or
""` and `page.get("image_png") or b""`, and in doing so produced:

| input | old behaviour | what I shipped |
|---|---|---|
| text chunk with no `text` | 500 | empty context line + **a citation with an empty snippet** |
| `results` entry with no `chunk` | 500 | `[page None] ` + a citation of `(None, None, '')` |
| page holding no image bytes | 500 | **an empty image** in the payload, a provider 400, a cap slot consumed, and `images_sent` reporting a page that was never sent |

The first two attach provenance to an answer that has none: the reader sees a
citation and concludes the claim was sourced. The third makes the **cost record
itself lie** — the thing added in the same commit to stop the system paying
for tokens it did not record now reports a page it did not send.

I had written, in this same change, that "a default is not a measurement" and
that a zero must be `None`. Then I wrote four defaults, in the function whose
numbers feed that record, while fixing a bug whose entire nature was a cost
nobody was recording.

They now skip and **count** — `unreadable_chunks`, `pages_without_image` —
which is neither a 500 nor a silent substitution. A malformed corpus becomes a
number you can read.

Also found in the same pass: three of the twenty new tests could not fail. The
PNG-signature guard was never executed (every non-PNG case in the parametrised
list was shorter than the length check that caught them all first), the
provider-usage normalisation was satisfied by a passthrough, and one test
asserted that two substrings appear somewhere in a docstring — which the exact
rewrite it existed to prevent would also have satisfied. The mutation testing I
ran had covered three guards and I had taken the suite's green as covering the
rest.

## The rule

Three things, in cost order:

1. **Isolate before you record.** A passing run tells you the conjunction. If
   you changed two things, you know nothing about either.
2. **Check the instrument before the finding.** A count above its ceiling, a
   set that collapses, a truncated log, a mutation that did not apply. These
   are free to check and they point at the ruler rather than the thing.
3. **Show the guard red.** On bad input and on good input, both, before it is
   believed — including the guards in this document.

And the one that generalises past this repository: **"I could not reproduce
this" and "this is wrong" are different findings.** Collapsing them is how a
careful review makes things worse. The sibling repository
[CodePilot-SWE](https://github.com/shiva-shivanibokka/CodePilot-SWE) has the
long version, where an audit replaced a correct figure with an incorrect one
for a reason that was specific, plausible and mistaken.
