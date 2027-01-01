#!/usr/bin/env python3
"""PreCompact: spend the one lever on what this repo loses first.

A compaction summary is the only thing an agent carries across the boundary,
and this hook writes the instructions for it. That is one lever, so it should
not be spent on anything the agent can simply re-read.

Not verified from inside this repo: that this harness feeds PreCompact stdout
into the summarisation prompt. It is documented to, and the hook is written on
that basis, but nothing here can force a compaction and read the result, so it
has not been watched working. If a future harness treats this stdout as
transcript-only the guidance below is inert rather than wrong. Said out loud
because an unverified premise stated confidently is this repository's recurring
defect, and a hook is the last place that should repeat it.

What CAN now be verified, and was the larger worry: that the hook is reached at
all. `.claude/settings.json` invokes it with `${CLAUDE_PROJECT_DIR}` inside
`args`, and a placeholder that arrives unexpanded gives a path that does not
exist, which fails silently -- the compaction proceeds without guidance and
nothing says so. The documentation says placeholders are substituted into each
`args` element and shows an example using exactly this one; that is strong, and
it is still reading rather than watching. So `_leave_a_trace` appends one line
to `.claude/hooks/last-fired.log` on every invocation, recording argv, the
working directory and whether argv[0] still contains a literal `${`. After the
next real compaction, read that file: a line with an expanded path is the
measurement, and an empty or missing file means the hook never ran.

Writing the log never blocks the guidance -- the trace is a nicety and the
stdout is the job, so a failure to write is swallowed.

What it deliberately does NOT restate: the layout, the retrieval modes, the
gate thresholds, the refusal contract. All of that is in CLAUDE.md, which is
read from disk again after compaction. Repeating it here would buy nothing and
crowd out what follows.

What it spends the lever on, in this repository's order of fragility:

1. Ran, read, or could not check. A summary flattens "I ran the suite and it
   passed" and "the file says the suite passes" into the same confident
   sentence. Five published claims in this repo were wrong that way at once,
   including one where the measurement had been taken with two environment
   variables set and only one of them written down.

2. Whether the suite actually ran. `USE_TF=0` is mandatory, and three modules
   cannot be collected without `img2table`. Without both the ignores and the
   variable, pytest aborts during collection and runs ZERO tests while
   printing something that reads like a result. "The suite passes" and "the
   suite did not run" look identical in a summary.

3. WHICH gate column was read. `gate_cross_modal` has 46 of 189 rows below
   0.25; the other three columns have none. "The gate refuses nothing" was
   true of one column, false of another, and got written as a general claim.
   A per-column finding must survive as a per-column finding.

4. Which sentinel shapes are real replies and which are plausible inventions.
   The test fixture once presented six strings as observed refusals when only
   one of them had ever occurred. Provenance is the first thing a summary
   drops and the last thing you can reconstruct.

5. Any number quoted from RESULTS.md or the eval_sop results, and whether it
   was re-derived in this session or copied from the file.

Never blocks: a compaction that proceeds without guidance is better than one
that does not proceed.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys

#: Keep well inside any plausible cap; the text below is ~1.5 KB.
STDOUT_CAP = 10_000

GUIDANCE = """\
When you write the compaction summary for this repository, carry these
forward by name. They are the things that have actually been lost here.

1. RAN vs READ vs COULD-NOT-CHECK. For every claim about behaviour, say which
   it was. Do not promote "the file says so" to "I verified it". If a
   measurement was taken with several environment variables set, say which one
   was isolated as doing the work -- a wrong one has been recorded here before.

2. Whether the test suite ACTUALLY RAN. It needs USE_TF=0, and
   tests/test_run_eval.py, tests/test_startup_warm.py and tests/test_tables.py
   must be --ignore'd or pytest aborts in collection and runs nothing. Record
   the pass/fail counts you saw. "No tests collected" is not a pass. The 19
   failures are pre-existing -- every one is `ModuleNotFoundError` for
   `img2table` or `doctr`, or the import error those cause in
   `app.ingest.tables`. Say so rather than re-discovering them.

3. WHICH COLUMN. Any finding about a gate, a score or a threshold must keep
   the column it came from. gate_cross_modal behaves differently from the
   other three, and a claim about "the gate" has already been wrong because of
   it.

4. PROVENANCE of any example string, especially sentinel or refusal replies.
   Mark each as observed-in-a-run or constructed-as-plausible. Never let a
   constructed example survive as an observed one.

5. Any number from RESULTS.md, BENCHMARK.md or eval_sop/results: quote it with
   whether it was re-derived this session or read from the file, and name the
   command if it was re-derived.

6. Open loops: a guard that was written but never shown failing, a defect
   found but not fixed, a number noticed as suspect but not chased.
"""


def main() -> int:
    """Always emit the guidance. Never block, never crash.

    Guarding only the parse step is not enough: `json.load` of a valid
    non-object returns a non-dict, and a `custom_instructions` that is not a
    string breaks `.strip()`. Either one would mean the hook writes NOTHING,
    spending the one lever on an empty string in exactly the cases where
    something unusual is happening.
    """
    payload = None
    try:
        # A bare `except (JSONDecodeError, ValueError, UnicodeDecodeError,
        # OSError)` missed the detached case: with stdin closed, `sys.stdin` is
        # None and `json.load` raises AttributeError, which escaped and exited
        # 1 -- writing nothing, which is the one outcome this hook exists to
        # avoid. Catching Exception is right here: there is no failure mode in
        # which staying silent beats emitting the guidance.
        payload = json.load(sys.stdin) if sys.stdin is not None else None
    except Exception:  # noqa: BLE001 - see above
        payload = None
    if not isinstance(payload, dict):
        payload = {}

    _leave_a_trace()

    out = GUIDANCE
    custom = payload.get("custom_instructions")
    if custom is not None and not isinstance(custom, str):
        # Say what arrived rather than dropping it: a non-string here means the
        # harness changed shape, which is worth seeing in the summary.
        custom = repr(custom)
    custom = (custom or "").strip()
    if custom:
        out += f"\nThe author also asked for:\n{custom[:1500]}\n"

    encoded = out.encode("utf-8")
    if len(encoded) > STDOUT_CAP:
        # Slice bytes, then drop any partial character the slice left behind,
        # so the result is always valid UTF-8.
        encoded = encoded[:STDOUT_CAP].decode("utf-8", "ignore").encode("utf-8")
    sys.stdout.buffer.write(encoded)
    return 0


def _leave_a_trace() -> None:
    """Append one line recording that this hook ran, and with what path.

    The question it settles is narrow and was the only one that mattered: does
    `${CLAUDE_PROJECT_DIR}` inside `args` reach this process expanded? An
    unexpanded placeholder is a path that does not exist, python exits 2, and a
    PreCompact failure is not surfaced -- so the hook would be inert and every
    document describing it would still be describing a working hook.

    Deliberately not a test: nothing in this repository can force a compaction,
    so the only honest instrument is a record left by the real event. Read
    `.claude/hooks/last-fired.log` after the next one.

    Never raises. The guidance is the job.
    """
    try:
        log = pathlib.Path(__file__).resolve().parent / "last-fired.log"
        unexpanded = "${" in (sys.argv[0] or "")
        line = json.dumps(
            {
                "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "argv": sys.argv,
                "cwd": os.getcwd(),
                "argv0_exists": os.path.exists(sys.argv[0]) if sys.argv else False,
                "argv0_holds_a_literal_placeholder": unexpanded,
                "project_dir_env": os.environ.get("CLAUDE_PROJECT_DIR"),
            }
        )
        with log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:  # noqa: BLE001 - see the docstring
        pass


if __name__ == "__main__":
    sys.exit(main())
