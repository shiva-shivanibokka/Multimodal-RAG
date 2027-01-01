"""What one answer costs, and the two things that were wasting it.

The duplicate-page case is the one these tests exist for. It was measured on
the shipped code before `context_budget` existed -- 3 retrieved chunks over 2
pages produced 2 images, 1 distinct -- so this is a regression test for a
defect that was observed, not one that was imagined.
"""

from __future__ import annotations

import struct
import zlib

import pytest
from app.generate.context_budget import (
    MAX_IMAGES,
    ContextCost,
    _png_size,
    assemble,
    spend_line,
)

SNIPPET = 200


def _png(width: int, height: int, tag: bytes = b"") -> bytes:
    """A real PNG header, so `_png_pixels` is reading what it reads in production.

    `tag` goes into a tEXt chunk purely to make each page's bytes distinct. A
    first version of the probe for this omitted it, every page rendered to
    identical bytes, and `len(set(images))` read 1 for five different pages --
    the test fixture manufacturing the very duplication under test.
    """

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    out = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    )
    if tag:
        out += chunk(b"tEXt", b"page" + tag)
    return out + chunk(b"IEND", b"")


def _pages(*indices: int) -> dict[int, dict]:
    return {i: {"index": i, "image_png": _png(595, 842, str(i).encode())} for i in indices}


def _figure(page: int) -> dict:
    return {
        "chunk": {
            "kind": "figure",
            "page": page,
            "bbox": [0, 0, 1, 1],
            "caption_text": f"Figure {page}",
        }
    }


def _text(page: int, text: str = "Revenue rose 12%.") -> dict:
    return {"chunk": {"kind": "text", "page": page, "bbox": [0, 0, 1, 1], "text": text}}


# ── the defect this module was written for ──────────────────────────────────


def test_one_page_is_sent_once_however_many_chunks_land_on_it():
    """The measured bug: two figures on page 3 sent page 3's image twice.

    Identical bytes, paid for twice, and the model shown the same page twice.
    """
    out = assemble([_figure(3), _figure(3), _text(4)], _pages(3, 4), SNIPPET)
    assert len(out.images) == 1
    assert len(set(out.images)) == 1
    assert out.cost.duplicate_pages_skipped == 1
    assert out.cost.distinct_pages == 1


def test_every_chunk_is_still_cited_even_when_its_image_was_a_duplicate():
    """De-duplicating the payload must not thin the evidence trail.

    The citation is how a reader checks the answer. Dropping one to save a
    token would be saving the wrong thing.
    """
    out = assemble([_figure(3), _figure(3), _text(4)], _pages(3, 4), SNIPPET)
    assert len(out.citation_parts) == 3


def test_distinct_pages_each_get_their_own_image():
    """The other direction: de-duplication must not collapse real pages."""
    out = assemble([_figure(3), _figure(4)], _pages(3, 4), SNIPPET)
    assert len(out.images) == 2
    assert len(set(out.images)) == 2, "two different pages produced identical bytes"
    assert out.cost.duplicate_pages_skipped == 0


# ── the cap ─────────────────────────────────────────────────────────────────


def test_the_image_count_is_bounded():
    """retrieve(k=5) can put five full pages in one request."""
    results = [_figure(p) for p in (3, 4, 5, 6, 7)]
    out = assemble(results, _pages(3, 4, 5, 6, 7), SNIPPET)
    assert len(out.images) == MAX_IMAGES
    assert out.cost.images_dropped == 5 - MAX_IMAGES


def test_a_dropped_page_is_counted_and_still_cited():
    """A short answer must be readable against what was left out."""
    results = [_figure(p) for p in (3, 4, 5, 6, 7)]
    out = assemble(results, _pages(3, 4, 5, 6, 7), SNIPPET)
    assert out.cost.images_dropped > 0
    assert len(out.citation_parts) == 5, (
        "a page whose image was dropped must still appear in the citations, or "
        "the reader cannot tell the answer was given without it"
    )


def test_neither_counter_claims_a_page_that_was_not_sent():
    """A page present in the session but holding no bytes counts as neither.

    Note what this does NOT test. `distinct_pages` was documented as a
    cross-check on `images_sent` -- "a gap means de-duplication has stopped
    working". It cannot be: `seen_pages` gains a page in the same branch that
    appends the image, so the two are equal by construction and no gap can
    arise. A reviewer proved it by mutating `distinct_pages` to
    `len(out.images)` with every test still passing. The comment claiming the
    cross-check has been removed rather than a test written to simulate it;
    the de-duplication guard is `test_one_page_is_sent_once...`, which does
    fail when de-duplication is removed.
    """
    pages = _pages(3)
    pages[4] = {"index": 4, "image_png": b""}
    out = assemble([_figure(3), _figure(4)], pages, SNIPPET)
    assert out.cost.images_sent == 1
    assert out.cost.distinct_pages == 1
    assert out.cost.pages_without_image == 1


def test_the_cap_is_overridable_for_callers_that_have_measured():
    out = assemble([_figure(p) for p in (3, 4, 5)], _pages(3, 4, 5), SNIPPET, max_images=1)
    assert len(out.images) == 1


# ── text, and the shape of the context ──────────────────────────────────────


def test_text_chunks_carry_their_page_number_into_the_context():
    out = assemble([_text(7, "Margins improved.")], _pages(7), SNIPPET)
    assert out.context_lines == ["[page 7] Margins improved."]
    assert out.images == []


def test_a_figure_with_no_stored_page_is_cited_but_sends_nothing():
    """The page can be missing: the session store is LRU and pages expire."""
    out = assemble([_figure(9)], _pages(3), SNIPPET)
    assert out.images == []
    assert len(out.citation_parts) == 1


def test_snippets_are_truncated():
    out = assemble([_text(1, "x" * 500)], _pages(1), 50)
    _, _, snippet = out.citation_parts[0]
    assert len(snippet) == 50


# ── the numbers, and what they are honest about ─────────────────────────────


def _chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data))
    )


def test_the_size_is_read_from_the_png_header():
    assert _png_size(_png(595, 842)) == (595, 842)


@pytest.mark.parametrize(
    ("label", "data"),
    [
        ("empty", b""),
        ("too short to hold an IHDR", b"not a png"),
        ("signature only", b"\x89PNG\r\n\x1a\n"),
        ("zero dimensions", _png(0, 0)),
        ("past the 8000px documented maximum", _png(9_000, 9_000)),
        # The cases above are all shorter than 24 bytes or have a bad size, so
        # the length check alone caught every one of them and the SIGNATURE
        # check never executed -- an untested guard sitting inside a test that
        # looked thorough. These two are >= 24 bytes with plausible content.
        ("a JPEG handed over as image_png", b"\xff\xd8\xff\xe0" + b"\x00" * 40),
        (
            "valid signature, first chunk is not IHDR",
            b"\x89PNG\r\n\x1a\n" + _chunk(b"tEXt", b"x" * 40) + _chunk(b"IEND", b""),
        ),
        # Every case above is caught by either the length or the IHDR-type
        # check, so the SIGNATURE check still never ran. This one isolates it:
        # a plausible IHDR at the right offset behind the wrong magic bytes.
        (
            "wrong magic bytes but an otherwise plausible IHDR",
            b"RIFF\x00\x00\x00\x00"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", 595, 842, 8, 2, 0, 0, 0)),
        ),
    ],
)
def test_an_unreadable_image_reports_no_size_rather_than_a_guess(label, data):
    """None means "could not read", and `images_sent` stays exact regardless.

    A guessed size would quietly become a reported token number. The last case
    is the one that matters: a file whose signature passes and whose first
    chunk is not IHDR would otherwise have bytes 16:24 read as a size from an
    unrelated chunk.
    """
    assert _png_size(data) is None, label


def test_the_token_figures_are_labelled_as_estimates():
    """They are arithmetic on pixels and characters, not provider truth.

    This matters because `spend_line` puts them next to a number that IS
    provider truth, and the two must not read alike.
    """
    cost = assemble([_figure(3), _text(4, "a" * 400)], _pages(3, 4), SNIPPET).cost
    reported = cost.as_dict()
    assert "estimated_text_tokens" in reported
    assert "estimated_image_tokens" in reported
    # Patches, not pixels/750: ceil(595/28) * ceil(842/28) = 22 * 31.
    assert reported["estimated_image_tokens"] == 22 * 31 == 682
    assert reported["estimated_text_tokens"] == reported["context_chars"] // 4


def test_a_provider_that_reported_nothing_gives_none_not_zero():
    """Zero would read as a free call and average into any total as measured."""
    line = spend_line(ContextCost(), None)
    assert line["reported"] is None
    line = spend_line(ContextCost(), {})
    assert line["reported"] is None


def test_provider_usage_is_reported_unchanged():
    line = spend_line(ContextCost(), {"input_tokens": 1234, "output_tokens": 56})
    assert line["reported"] == {"input_tokens": 1234, "output_tokens": 56}


def test_only_the_two_token_fields_survive_into_the_record():
    """A passthrough `dict(usage)` satisfied the test above, so this one exists.

    Anthropic's cache fields are billed and are NOT inside `input_tokens`. They
    must not leak into a record whose two keys are read as the whole cost, or
    the comparison the feature exists for reads as agreement.
    """
    line = spend_line(
        ContextCost(),
        {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 9000,
            "cache_creation_input_tokens": 400,
        },
    )
    assert set(line["reported"]) == {"input_tokens", "output_tokens"}


def test_the_estimate_and_the_truth_are_both_present_and_separate():
    """So the estimate can be checked against the bill rather than trusted."""
    cost = assemble([_figure(3)], _pages(3), SNIPPET).cost
    line = spend_line(cost, {"input_tokens": 900, "output_tokens": 20})
    assert line["estimated"]["estimated_image_tokens"] > 0
    assert line["reported"]["input_tokens"] == 900
    assert set(line) == {"estimated", "reported"}


# ── the claim the module makes about page cost ──────────────────────────────


def test_a_figure_chunk_sends_its_page_and_does_not_substitute_the_caption():
    """The behaviour the "do not swap images for captions" rule actually means.

    This replaced a test that grepped the module docstring for two substrings.
    That test passed on any docstring containing them anywhere -- including the
    exact rewrite it existed to prevent -- so it guarded nothing. A rule worth
    keeping is worth asserting against behaviour.
    """
    out = assemble([_figure(3)], _pages(3), SNIPPET)
    assert len(out.images) == 1, "the page image must still be sent"
    _, _, snippet = out.citation_parts[0]
    assert snippet == "Figure 3", "the caption belongs in the citation"
    assert not out.context_lines, (
        "a caption must not be promoted into the context in place of the image"
    )


# ── failing closed on malformed input ───────────────────────────────────────
#
# Every one of these was a silent default before an adversarial review: the old
# loop raised KeyError (a 500), the first rewrite substituted `or ""` / `or b""`
# (a wrong answer with a citation attached), and this is the third shape -- skip
# it, count it, and let the count be read.


@pytest.mark.parametrize(
    ("label", "result"),
    [
        ("no chunk key at all", {}),
        ("chunk is not a dict", {"chunk": "text"}),
        ("text chunk with no page", {"chunk": {"kind": "text", "bbox": [0, 0, 1, 1]}}),
        ("text chunk with no bbox", {"chunk": {"kind": "text", "page": 2}}),
        (
            "text chunk with no text",
            {"chunk": {"kind": "text", "page": 2, "bbox": [0, 0, 1, 1]}},
        ),
        (
            "text chunk whose text is not a string",
            {"chunk": {"kind": "text", "page": 2, "bbox": [0, 0, 1, 1], "text": 7}},
        ),
    ],
)
def test_an_unreadable_chunk_is_skipped_and_counted_never_half_reported(label, result):
    """No empty context line, and above all no empty-snippet citation.

    A citation with an empty snippet is the worst available outcome: the answer
    reads as sourced and the source proves nothing.
    """
    out = assemble([result], _pages(2), SNIPPET)
    assert out.context_lines == [], label
    assert out.citation_parts == [], label
    assert out.cost.unreadable_chunks == 1, label


def test_one_bad_chunk_does_not_discard_the_good_ones():
    out = assemble(
        [{"chunk": {"kind": "text", "page": 2, "bbox": [0, 0, 1, 1]}}, _text(3, "Real.")],
        _pages(2, 3),
        SNIPPET,
    )
    assert out.context_lines == ["[page 3] Real."]
    assert out.cost.unreadable_chunks == 1


@pytest.mark.parametrize("png", [b"", None, "not bytes"])
def test_a_page_holding_no_image_bytes_is_never_sent_as_an_empty_image(png):
    """base64 of b"" is "", which the provider rejects with an unhelpful 400.

    It must also not occupy a cap slot or be counted as a page that was sent --
    a cost record claiming a page it did not send is a measurement that lies.
    """
    out = assemble([_figure(3)], {3: {"index": 3, "image_png": png}}, SNIPPET)
    assert out.images == []
    assert out.cost.images_sent == 0
    assert out.cost.pages_without_image == 1
    assert len(out.citation_parts) == 1, "the chunk is still cited"


def test_an_empty_page_does_not_consume_a_cap_slot():
    pages = _pages(3, 4, 5)
    pages[9] = {"index": 9, "image_png": b""}
    out = assemble(
        [_figure(9), _figure(3), _figure(4), _figure(5)], pages, SNIPPET, max_images=3
    )
    assert out.cost.images_sent == 3, "the empty page must not crowd out a real one"
    assert out.cost.pages_without_image == 1
    assert out.cost.images_dropped == 0


def test_images_dropped_counts_pages_not_chunks():
    """The field comment says "pages". It counted chunks.

    Three chunks on one over-cap page is one page dropped, not three.
    """
    out = assemble(
        [_figure(1), _figure(2), _figure(3), _figure(4), _figure(4), _figure(4)],
        _pages(1, 2, 3, 4),
        SNIPPET,
        max_images=3,
    )
    assert out.cost.images_sent == 3
    assert out.cost.images_dropped == 1, "page 4 is one dropped page, not three"


def test_every_counter_reaches_as_dict():
    """A counter that nothing reads is a measurement thrown away.

    `image_pixels` was accumulated on every image and read by nothing -- not
    `as_dict`, not `spend_line`, not a test, not the API. It is gone; this
    catches the next one while it is still cheap, by comparing the dataclass's
    own int fields against the keys `as_dict` emits rather than against a list
    written by hand.

    `image_dimensions` is exempt and named here: it is a list, and it IS read,
    by `estimated_image_tokens`, which sums per image because ceil() applies
    per image.
    """
    import dataclasses

    exported = set(ContextCost().as_dict())
    counters = {
        f.name
        for f in dataclasses.fields(ContextCost)
        if f.type in ("int", int)
    }
    assert counters, "no int fields found; did ContextCost stop being a dataclass?"
    orphans = sorted(counters - exported)
    assert not orphans, (
        f"{orphans} are counted and never exported. Either put them in "
        "as_dict() or delete them -- a number accumulated and discarded reads "
        "as available to the next person who needs one."
    )
