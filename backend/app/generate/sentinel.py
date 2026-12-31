"""Recognising the model's no-answer sentinel.

Its own module, with no heavy imports, so that the evaluation scripts can
use the SHIPPED predicate rather than re-typing it. eval_sop/05_analyze_
generation.py did re-type it -- as `"not_in_documents" in text.lower()` --
and that copy missed "NotINDOCUMENTS", which is how a count of 31 came to
be published where the data says 32. A probe that reimplements the thing it
measures cannot notice the thing changing.
"""

import re

NOT_IN_DOCUMENTS = "NOT_IN_DOCUMENTS"

#: The prompt says "reply exactly", and the model mostly does not. Across the
#: 435 RAG replies in ``eval_sop/results/generation_llama3.2_latest_T0.7.jsonl``
#: 115 carried the token and only 6 carried it exactly. Comparing with ``==``
#: served 32 of the rest to the reader as answers -- 4 on answerable questions,
#: 28 on out-of-corpus ones -- and the NLI gate then marked all 32 "supported"
#: with a page citation, so the layer that exists to catch unsupported answers
#: certified the model's own refusal token instead.
#:
#: Two rules, because there are two different things to recognise.
#:
#: ``_TOKEN_RE`` is the artificial identifier: the words joined by underscores
#: or hyphens, run together, or shouted in capitals. Nothing in a scanned
#: business document is written that way, so finding it ANYWHERE in a reply, at
#: any length, means the model is refusing. This is what catches a hedged
#: refusal -- "I could not find an answer to your question. NOT_IN_DOCUMENTS."
#: -- which an earlier version of this fix let through because it bounded the
#: match at 80 characters and that reply is 94.
#:
#: ``_PHRASE_RE`` is the ordinary English phrase, which the model also produced
#: once ("Not in documents"). It is matched only when it is the WHOLE reply,
#: because as part of a sentence it is ordinary prose: "the 2019 records were
#: not in documents provided" is an answer to a question about 2019, and
#: refusing it would trade one silent failure for another. The earlier version
#: refused exactly that, while claiming in this comment that its length bound
#: prevented it -- the bound does not touch short replies, which is where the
#: overreach actually was.
#:
#: Both halves are measured, not reasoned: see the tests, which carry the real
#: replies and the cases that pin each direction.
_TOKEN_RE = re.compile(
    r"NOT[_\-]*IN[_\-]*DOCUMENTS"          # NOT_IN_DOCUMENTS, NOT-IN-DOCUMENTS, NOTINDOCUMENTS
    r"|NOT\s+IN\s+DOCUMENTS"               # NOT IN DOCUMENTS (shouted)
    r"|NOT[_\-\s]*IN[_\-\s]*DOCUMENTS",   # any mixture of the above separators
    re.IGNORECASE,
)

#: The same words as plain prose. Only a whole-reply match counts.
_PHRASE_RE = re.compile(r"^\W*not\s+in\s+documents\W*$", re.IGNORECASE)


def looks_like_the_token(fragment: str) -> bool:
    """True when the match is the artificial identifier, not English prose.

    The identifier is distinguishable from the phrase by how it is written: it
    uses a non-space separator, runs the words together with no separator at
    all, or shouts. Lowercase words separated by spaces are prose.

    The no-whitespace case is not hypothetical and not an edge case worth
    skipping: the single reply "NotINDOCUMENTS" is the one the original count
    of these missed, which is how 31 came to be published where the data says
    32. It is mixed case and separator-free, so neither of the other two tests
    sees it. English does not run those three words together.
    """
    return (
        bool(re.search(r"[_\-]", fragment))
        or fragment.upper() == fragment
        or not re.search(r"\s", fragment)
    )


def is_refusal(text: str) -> bool:
    """Whether a model reply is the no-answer sentinel, in any of its forms."""
    stripped = text.strip()
    if _PHRASE_RE.match(stripped):
        return True
    return any(
        looks_like_the_token(m.group(0)) for m in _TOKEN_RE.finditer(stripped)
    )
