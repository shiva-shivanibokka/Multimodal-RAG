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

What it covers imperfectly: Bash. A shell command can write anywhere, and
deciding whether an arbitrary command writes to a path is not something a
regex settles. This matters more than it sounds, because some agent harnesses
instruct the agent to prefer `sed`, `cat >` and heredocs over the Edit tool --
so on those the unguarded path is the DEFAULT one, not an exotic one. What is
checked is the shell's obvious file-mutating forms (redirection, sed -i, tee,
cp, mv, rm and friends) aimed at a results path. What is deliberately NOT
blocked is running a script that happens to name a results file as its input:
`python 05_analyze_generation.py results/generation_....jsonl` both reads and
writes results, and it is exactly what this hook wants to encourage.

So this is a speed bump on the obvious routes, not a wall. A determined write
through Bash still lands. The guarantee is the rule in CLAUDE.md plus review;
the hook exists to make the wrong thing require a decision rather than a
reflex, and to say out loud which one it is.
"""

import json
import os
import re
import sys

#: Matches eval_sop/results/... on either slash, at any depth, so it catches an
#: absolute Windows path, a repo-relative one, and a path reached via "..".
_RESULTS = re.compile(r"eval_sop[\\/]+results[\\/]+", re.IGNORECASE)


#: Shell forms that change a file. Redirection is matched separately because it
#: binds to the path rather than appearing as a command word.
_SHELL_WRITERS = re.compile(
    r"(?:^|[|&;]|\s)(?:sed\s+[^|;&]*-i|tee|cp|mv|rm|truncate|dd|install|shred"
    r"|touch|chmod)\s",
    re.IGNORECASE,
)
_REDIRECT_TO_RESULTS = re.compile(
    r">>?\s*[\"\']?[^\s\"\'|;&]*eval_sop[\\/]+results[\\/]+", re.IGNORECASE
)


def _bash_writes_to_results(command: str) -> bool:
    """Whether a shell command plausibly writes into eval_sop/results/.

    Deliberately asymmetric: a redirection INTO a results path is taken as a
    write on its own, while a mutating command word only counts when a results
    path is somewhere in the same command. Running a script that names a
    results file is not a write by this test -- that is the supported way to
    change one.
    """
    if _REDIRECT_TO_RESULTS.search(command):
        return True
    return bool(_RESULTS.search(command)) and bool(_SHELL_WRITERS.search(command))


def _target(tool_name: str, tool_input: dict) -> str:
    if tool_name == "Bash":
        command = tool_input.get("command") or ""
        return "eval_sop/results/ (via shell)" if _bash_writes_to_results(command) else ""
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

    via_shell = path.endswith("(via shell)")
    name = (
        "that shell command writes under eval_sop/results/"
        if via_shell
        else f"{os.path.basename(path)} is under eval_sop/results/"
    )
    print(
        f"Blocked: {name}, which holds output.\n"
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
        f"or money. Do not re-run them to fix an unrelated field.\n"
        f"\n"
        f"If this command only READS a results file, or runs a script that\n"
        f"writes one, rephrase it so the mutating word and the results path\n"
        f"are not in the same command -- this check cannot tell them apart,\n"
        f"and it is set to refuse rather than to guess.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
