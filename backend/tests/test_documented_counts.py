"""The documented collection count, checked against a real collection.

Three numbers have been wrong in this repository's own paragraph about
recording numbers wrongly: "35 tests" (true of one module, not the suite),
"none" (not true at all), and then **163** -- correct when written and 17
tests stale by the time a review measured it. Three corrections by hand is
enough evidence that a figure nothing checks does not stay right.

CodePilot-SWE and Autonomous-ML-Pipeline-Builder both caught their own drift
during that same review, because both have a test exactly like this one. This
repository did not have one, so its drift was found by a person reading.

What is checked is the number stated in three places, against `--collect-only`
run the way those places say to run it: `USE_TF=0` and the three `--ignore`
flags. That combination is exactly reproducible on a machine without the OCR
extras installed. It is NOT the whole suite: `img2table` and `python-doctr`
are declared in `requirements.txt`, and where they are installed the three
ignored modules collect as well and the total is higher. The documented figure
is the one a reader can reproduce from the documented command, which is what a
documented figure is for.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent

#: The modules the documented command excludes, and why: each imports
#: `img2table`, which is declared in requirements.txt but optional in practice.
#: A collection error aborts pytest entirely, so without these the documented
#: command runs nothing at all -- which is why they are in the command.
IGNORED = ("tests/test_run_eval.py", "tests/test_startup_warm.py", "tests/test_tables.py")

#: Every place that states the figure, with the pattern that finds it. A new
#: place is not covered by arriving; add it here.
SITES = {
    "CLAUDE.md": r"`USE_TF=0` collects \*\*(\d+) tests with no errors",
    "docs/working-with-ai-tools.md": r"\| `USE_TF=0` \| \*\*(\d+)\*\* \| 0 \|",
    ".claude/skills/run-the-suite/SKILL.md": r"collects \*\*(\d+) tests, 0 errors",
}


def _collected() -> int:
    env = dict(os.environ, USE_TF="0")
    argv = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    argv += [f"--ignore={m}" for m in IGNORED]
    proc = subprocess.run(argv, cwd=BACKEND, env=env, capture_output=True, text=True)
    found = re.search(r"(\d+) tests? collected", proc.stdout)
    assert found, (
        "could not read a collection count. If this says an import failed, the "
        "documented command is broken, which is the more important finding.\n"
        f"{proc.stdout[-2000:]}"
    )
    return int(found.group(1))


def test_the_documented_collection_count_matches_a_real_collection():
    collected = _collected()
    wrong = []
    for rel, pattern in SITES.items():
        text = (REPO / rel).read_text(encoding="utf-8")
        match = re.search(pattern, text)
        assert match, f"{rel}: nothing matched {pattern!r} -- did the wording change?"
        claimed = int(match.group(1))
        if claimed != collected:
            wrong.append(f"{rel} says {claimed}")
    assert not wrong, (
        f"USE_TF=0 collects {collected} tests, but: {'; '.join(wrong)}. "
        "Update the docs. Do not change this test to match them."
    )


def test_the_ignored_modules_are_ignored_for_a_reason_that_still_holds():
    """Each ignored module must still be one that cannot be collected here.

    An `--ignore` that is no longer needed hides tests, and this list is copied
    into three documents. If `img2table` gets installed, these collect and the
    documented figure is no longer the whole story -- so the list is checked
    against reality rather than trusted.
    """
    try:
        import img2table  # noqa: F401
    except ImportError:
        for module in IGNORED:
            assert (BACKEND / module).exists(), f"{module} is ignored and does not exist"
        return
    pytest.fail(
        "img2table is installed, so the three --ignore flags in CLAUDE.md, "
        "docs/working-with-ai-tools.md and .claude/skills/run-the-suite/SKILL.md "
        "are excluding tests that would now collect. Re-measure the documented "
        "count without them, or say in those documents that the figure is the "
        "no-OCR-extras one."
    )
