"""What one answer costs to ask, and the two cheap mistakes it was making.

Assembling the prompt was eleven lines inside ``answer_question``: walk the
retrieved chunks, append text to the context, append a page image for every
figure or page chunk. Two things were wrong with it, and one thing that looks
wrong is not.

**The same page was sent more than once.** Images were appended per CHUNK, and
several chunks can sit on one page. Two figures on page 3 put page 3's image in
the payload twice -- identical bytes, paid for twice, and the model shown the
same page twice. Measured on the shipped code before this module existed: 3
retrieved chunks over 2 pages produced 2 images, 1 distinct. Keying by page
fixes it outright; there is no trade-off to weigh.

**Nothing bounded the image count.** ``retrieve(..., k=5)``, so five figure
chunks on five pages put five full-page images in one request.

**What is NOT wrong: images are not obviously the expensive part.** The
instinct is that a page image must cost far more than its text, and that
sending captions instead is a free win.

One page image, at this repo's render settings -- ``page.get_pixmap()`` with no
arguments, so 72 dpi, 595x842 for A4 (`app/ingest/loader.py:30`) -- costs, by
the documented patch formula:

    ceil(595/28) * ceil(842/28)  =  22 * 31  =  682 visual tokens

That number is exact and re-derivable. What costs the same in text is NOT a
measurement here, and was written as one: at roughly four characters to a
token, 682 tokens is about **2,730 characters of text**. That is the
break-even, and it is the honest form of the claim:

    a page carrying MORE than ~2,730 characters costs less as an image
    a page carrying LESS                        costs more as an image

A text-dense A4 page typically runs 3,000-3,500 characters, so it sits at or
just past break-even: the image costs about what its text costs, and carries
the layout the text loses. A figure page whose only text is a short caption
sits two orders of magnitude below it: the image is the expensive part and also
the only thing that answers the question.

An earlier version of this docstring gave "667 image tokens vs ~660 tokens of
text = 1.0x" and "vs ~6 tokens of caption = 111x", called both **measured**,
and cited `pixels / 750`. Three things were wrong: the formula was the older
published one (667 should be 682), and the text-side figures -- 660 and 6 --
had no derivation anywhere in the repository. They were plausible numbers for a
page nobody had opened, in a module whose own subject is unverified numbers.
An adversarial review found it; proof-reading had not.

So this module does NOT decide between image and caption. A flat rule would be
wrong in one direction or the other on every document, and the right decision
needs the question, which retrieval has already used. It de-duplicates, it
caps, and it records what was sent so the decision can be made on numbers
later instead of on the instinct above, which was wrong by 100x in the case I
first assumed.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from typing import Any

#: Most page images in one request. Five chunks can sit on five pages, and at
#: 682 tokens each that is 3,410 tokens of images before any text.
#:
#: Three is a bound, not a measurement, and nothing here knows whether a fourth
#: page would have been the one that answered -- an earlier version of this
#: comment claimed it "has rarely been", which was an empirical claim with no
#: data behind it, in the same sentence that denied measuring anything. It is
#: here to be changed by whoever measures it.
MAX_IMAGES = 3

#: Claude processes an image in 28x28-pixel patches, each one a visual token,
#: so an image costs ceil(w/28) * ceil(h/28). Used for REPORTING, never for
#: billing: the provider's own usage is the truth, and `providers.py` now keeps
#: it instead of discarding it.
#:
#: This started out as `pixels / 750`, the older published estimate, which put
#: a 595x842 page at 667 tokens instead of 682. The conclusions below did not
#: move, but the sourcing was wrong, and the fix came from an adversarial
#: review rather than from re-reading the page.
_PATCH_PX = 28

#: Rough characters per token for English prose. An estimate, labelled as one.
_CHARS_PER_TOKEN = 4


@dataclass
class ContextCost:
    """What went into one request. Estimates are named as estimates."""

    context_chars: int = 0
    images_sent: int = 0
    #: Distinct pages among those images. This is NOT a cross-check on
    #: images_sent: a page enters `seen_pages` in the same branch that appends
    #: its image, so the two are equal by construction. It was documented as a
    #: cross-check until a reviewer mutated it to `len(images)` and every test
    #: still passed.
    distinct_pages: int = 0
    #: Pages dropped by MAX_IMAGES, so a short answer can be read against
    #: whether the page that mattered was left out.
    images_dropped: int = 0
    duplicate_pages_skipped: int = 0
    #: (width, height) per image actually sent, so the patch formula can be
    #: applied per image. A page whose size could not be read contributes
    #: nothing here and so costs 0 estimated tokens -- `images_sent` stays the
    #: figure that is always exact.
    image_dimensions: list[tuple[int, int]] = field(default_factory=list)
    #: Chunks that could not be read: no ``chunk``, no ``page``, or a text
    #: chunk with no ``text``. The old code raised KeyError on these, which was
    #: a 500. Emitting an empty context line and an empty-snippet citation
    #: instead would be worse than either: a citation that proves nothing,
    #: attached to an answer that looks sourced. They are skipped and counted,
    #: so a malformed corpus is visible rather than silent.
    unreadable_chunks: int = 0
    #: Pages present in the session but holding no image bytes. Counted
    #: separately because base64 of b"" is the empty string, which a provider
    #: rejects, and which would otherwise occupy a cap slot and be reported as
    #: a page that was sent.
    pages_without_image: int = 0

    @property
    def estimated_text_tokens(self) -> int:
        return self.context_chars // _CHARS_PER_TOKEN

    @property
    def estimated_image_tokens(self) -> int:
        """Visual tokens for the pages sent, by the documented patch formula.

        Summed per page rather than from total pixels: ceil() applies to each
        image's own width and height, so ceil-ing a total would be a different
        and smaller number.
        """
        return sum(
            math.ceil(w / _PATCH_PX) * math.ceil(h / _PATCH_PX)
            for w, h in self.image_dimensions
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "context_chars": self.context_chars,
            "images_sent": self.images_sent,
            "distinct_pages": self.distinct_pages,
            "images_dropped": self.images_dropped,
            "duplicate_pages_skipped": self.duplicate_pages_skipped,
            "unreadable_chunks": self.unreadable_chunks,
            "pages_without_image": self.pages_without_image,
            # Named `estimated_` because they are arithmetic on pixels and
            # characters, not anything a provider reported.
            "estimated_text_tokens": self.estimated_text_tokens,
            "estimated_image_tokens": self.estimated_image_tokens,
        }

    #: `image_pixels` used to live here: a running total of width*height,
    #: accumulated on every image and read by nothing -- not this dict, not
    #: `spend_line`, not a test, not the API. Its only plausible use is
    #: dividing it by 750 or ceil-ing it to get visual tokens, which is exactly
    #: the calculation `estimated_image_tokens` exists to avoid: ceil() applies
    #: per image, so a total gives a different and smaller number. A field
    #: whose only use would be wrong is worse than no field, because the next
    #: person finds it and uses it. Removed rather than commented.
    #: `test_every_counter_reaches_as_dict` catches the next one on arrival.


@dataclass
class AssembledContext:
    context_lines: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    #: (page_index, bbox, snippet) for the caller to build Citations from.
    #: Kept as plain tuples so this module does not import the API schema.
    citation_parts: list[tuple[int, Any, str]] = field(default_factory=list)
    cost: ContextCost = field(default_factory=ContextCost)


def _png_size(png: bytes) -> tuple[int, int] | None:
    """(width, height) from a PNG header, or None if it cannot be read.

    Reads the IHDR rather than decoding the image: this runs on every answer
    and the number only feeds a reported estimate. None means "could not read",
    and an unreadable image contributes no estimated tokens rather than a
    guessed size -- the count of images SENT is the figure that is always
    exact.

    The width and height live in the IHDR, which the spec requires to be the
    first chunk, so interlacing, bit depth and animation do not affect this.
    What it cannot catch is a file with a valid signature whose first chunk is
    something else: bytes 16:24 are then read as a size from an unrelated
    chunk. Checking the chunk type closes that, and costs one comparison.
    """
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if png[12:16] != b"IHDR":
        return None
    width = int.from_bytes(png[16:20], "big")
    height = int.from_bytes(png[20:24], "big")
    # 8000x8000 is the documented per-image maximum; anything past it is a
    # misread header, not a page.
    if not (0 < width <= 8000 and 0 < height <= 8000):
        return None
    return width, height


def assemble(
    results: list[dict],
    pages_by_index: dict[int, dict],
    snippet_len: int,
    max_images: int = MAX_IMAGES,
) -> AssembledContext:
    """Build the prompt's context, images and citations from retrieved chunks.

    Every retrieved chunk still produces a citation, including one whose page
    image was de-duplicated or dropped. The citation is how the answer is
    checked; suppressing it to save a token would be saving the wrong thing.
    """
    out = AssembledContext()
    seen_pages: set[int] = set()

    # Pages whose image was wanted but not sent, so a second chunk on an
    # already-dropped page is not counted as another drop. `images_dropped`
    # names pages, as its field comment says.
    dropped_pages: set[int] = set()

    for result in results:
        chunk = result.get("chunk")
        if not isinstance(chunk, dict):
            out.cost.unreadable_chunks += 1
            continue
        page_index = chunk.get("page")
        bbox = chunk.get("bbox")
        if page_index is None or bbox is None:
            # Citation(page=..., bbox=...) requires both. Emitting one with
            # None would raise in pydantic and take the whole answer down for
            # one bad chunk; emitting a hollow one would be worse still.
            out.cost.unreadable_chunks += 1
            continue

        if chunk.get("kind") in ("figure", "page"):
            snippet = chunk.get("caption_text") or f"[{chunk.get('kind')}]"
            out.citation_parts.append((page_index, bbox, snippet[:snippet_len]))

            page = pages_by_index.get(page_index)
            if page is None:
                continue
            if page_index in seen_pages:
                out.cost.duplicate_pages_skipped += 1
                continue

            png = page.get("image_png")
            if not isinstance(png, bytes) or not png:
                # base64 of b"" is "", which the provider rejects with a 400
                # that names nothing useful. Counted, never sent, and it does
                # not consume a slot or inflate images_sent.
                out.cost.pages_without_image += 1
                continue

            if len(out.images) >= max_images:
                if page_index not in dropped_pages:
                    dropped_pages.add(page_index)
                    out.cost.images_dropped += 1
                continue

            out.images.append(base64.b64encode(png).decode("ascii"))
            seen_pages.add(page_index)
            size = _png_size(png)
            if size is not None:
                out.cost.image_dimensions.append(size)
        else:
            text = chunk.get("text")
            if not isinstance(text, str) or not text:
                out.cost.unreadable_chunks += 1
                continue
            out.context_lines.append(f"[page {page_index}] {text}")
            out.citation_parts.append((page_index, bbox, text[:snippet_len]))

    out.cost.context_chars = sum(len(line) for line in out.context_lines)
    out.cost.images_sent = len(out.images)
    out.cost.distinct_pages = len(seen_pages)
    return out


def spend_line(cost: ContextCost, usage: dict | None) -> dict[str, Any]:
    """One record of what an answer cost, estimate and truth side by side.

    The provider's own usage is the truth and is reported unchanged, including
    its absence: a provider that reported nothing gives `reported` None, not
    zero. The estimates are kept beside it so the two can be compared -- the
    whole reason the estimates are labelled.
    """
    record = {"estimated": cost.as_dict(), "reported": None}
    if isinstance(usage, dict) and usage:
        record["reported"] = {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        }
    return record
