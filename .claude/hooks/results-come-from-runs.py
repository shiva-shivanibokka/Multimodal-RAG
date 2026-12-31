#!/usr/bin/env python3
"""PreToolUse: a results file is output, not a document.

Everything under eval_sop/results/ was written by one of the numbered scripts.
Editing one by hand converts a measurement into an assertion and leaves no way
to tell afterwards which it is -- the file still looks like output, and the
next person to read a number out of it has no reason to doubt it.

This repo has already paid for that confusion in the other direction: a
paragraph in RESULTS.md reported 31 replies where the data says 32, and it
stood for two months because nothing recomputed it from the file. A number and
its source drifting apart is the recurring failure here, and the cheapest
place to stop it is to keep the source untouchable.

Blocks rather than warns. PreToolUse exit 2 stops the call, which is the whole
point: after a PostToolUse warning the file is already changed, and a hand edit
to a results file is not something you want to undo from memory.

What it deliberately does NOT block:
  - the scripts themselves, which are meant to be edited;
  - results written by a script, because a script does not go through Edit or
    Write tool calls;
  - RESULTS.md and README.md, which are prose about the results and are
    supposed to be written by hand -- with a recomputation behind each number,
    which this hook cannot check and does not pretend to.
"""

import json
import os
import re
import sys

#: Matches eval_sop/results/... on either slash, at any depth, so it catches an
#: absolute Windows path, a repo-relative one, and a path reached via "..".
_RESULTS = re.compile(r"eval_sop[\\/]+results[\\/]+", re.IGNORECASE)


def _target(tool_name: str, tool_input: dict) -> str:
    if tool_name == "NotebookEdit":
        return tool_input.get("notebook_path") or ""
    return tool_input.get("file_path") or ""


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        # Nothing to judge. Never block on a payload we failed to parse: a
        # guard that blocks when its own input is malformed stops the session
        # for a reason that has nothing to do with the edit.
        return 0

    tool_input = payload.get("tool_input") or {}
    path = _target(payload.get("tool_name") or "", tool_input)
    if not path or not _RESULTS.search(os.path.normpath(path)):
        return 0

    name = os.path.basename(path)
    print(
        f"Blocked: {name} is under eval_sop/results/, which holds output.\n"
        f"\n"
        f"Whatever this file should say, it should say it because a script\n"
        f"wrote it. Editing it by hand makes the number an assertion wearing\n"
        f"the clothes of a measurement, and nothing downstream can tell the\n"
        f"difference afterwards.\n"
        f"\n"
        f"Re-run the stage that produces it (eval_sop/00_ingest.py through\n"
        f"08_sensitivity.py). If the number is wrong because the code is\n"
        f"wrong, fix the code and re-run. If you are correcting prose ABOUT a\n"
        f"result, edit RESULTS.md or README.md instead -- those are meant to\n"
        f"be written by hand, and the rule there is that every number is\n"
        f"recomputed from this file first.\n"
        f"\n"
        f"04_generation.py and 06_nli_ragtruth.py call a model and cost time\n"
        f"or money. Do not re-run them to fix an unrelated field.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
