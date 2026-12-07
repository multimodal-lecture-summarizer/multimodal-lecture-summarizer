"""Interleave slide OCR into the lecture transcript so LED sees what was on screen.

Pure text logic, no model imports. With no usable OCR the result is exactly the plain
transcript (" ".join of stripped utterance texts), so callers can fall back losslessly.

With `layout=True`, the OCR lines that the slide-element detector placed inside a table, chart,
photo or illustration box are grouped into one labelled unit ("Table: epoch; loss; 1; 0.82"),
set where the element's first line sits in the OCR reading order. LED reads text only, so the
boxes are used here to structure the text and never reach it as numbers. A slide without stored
OCR boxes, or whose elements hold no text, gives exactly the flat output.
"""

from __future__ import annotations

import re
from typing import Any

MAX_OCR_SHARE = 0.20  # total OCR words / transcript words
MAX_WORDS_PER_SLIDE = 60
SLIDE_PREFIX = "Slide:"

_LINE_SPLIT = re.compile(r"\s*\|\s*|\r?\n")
_HAS_WORD = re.compile(r"[^\W\d_]{3}")  # a run of 3+ letters; drops page numbers and stray symbols
_TRAILING_PUNCT = ".:;,"
_HAS_ALNUM = re.compile(r"\w")

ELEMENT_PREFIXES = {"table": "Table:", "chart": "Chart:", "photo": "Photo:", "illustration": "Figure:"}
# An element unit that does not fit the slide's word share is cut to the words left, as long as
# the label and at least three words of its text fit; a shorter cut carries nothing useful.
MIN_ELEMENT_WORDS = 4


def split_ocr_lines(ocr_text: str | None) -> list[str]:
    """Split stored OCR text (' | ' joined, or newline separated) into whitespace-normalized lines."""
    if not ocr_text:
        return []
    lines = (" ".join(part.split()) for part in _LINE_SPLIT.split(str(ocr_text)))
    return [line for line in lines if line]


def _usable_lines(ocr_text: str | None) -> list[str]:
    cleaned = (_clean(line) for line in split_ocr_lines(ocr_text))
    return [line for line in cleaned if _HAS_WORD.search(line)]


def _clean(line: str) -> str:
    return line.rstrip(_TRAILING_PUNCT).strip()


def _element_unit(element: dict) -> str | None:
    """"Table: cell; cell; ..." from the OCR lines inside one element, or None if it holds no words.

    Cells keep numbers (table values matter) but an element with no word at all, such as the
    tick values of a chart axis, is dropped like any other noise line.
    """
    cells = [_clean(line) for line in split_ocr_lines(element.get("text"))]
    cells = [cell for cell in cells if _HAS_ALNUM.search(cell)]
    if not any(_HAS_WORD.search(cell) for cell in cells):
        return None
    label = str(element.get("label") or "").strip().lower()
    prefix = ELEMENT_PREFIXES.get(label, f"{label.capitalize() or 'Element'}:")
    return f"{prefix} {'; '.join(cells)}"


def layout_units(slide: dict) -> list[tuple[str, bool]] | None:
    """OCR of one normalized slide as (text, is_element) units in reading order.

    None when the slide has no OCR boxes or no element owns a line: the caller then uses the flat
    `ocr_text` lines. Lines outside every element keep PaddleOCR's order (top to bottom, left to
    right); an element takes the place of its first line.
    """
    blocks = slide.get("ocr_blocks") or []
    elements = slide.get("slide_elements") or []
    owner: dict[Any, int] = {}
    for position, element in enumerate(elements):
        for index in element.get("ocr_line_indices") or []:
            owner.setdefault(index, position)
    if not blocks or not owner:
        return None

    units: list[tuple[str, bool]] = []
    placed: set[int] = set()
    for block in blocks:
        position = owner.get(block.get("line_index"))
        if position is None:
            units.extend((line, False) for line in _usable_lines(block.get("text")))
        elif position not in placed:
            placed.add(position)
            unit = _element_unit(elements[position])
            if unit:
                units.append((unit, True))
    return units


def _utterance_start(utterance: dict, fallback: float) -> float:
    for key in ("start", "start_seconds"):
        try:
            return float(utterance[key])
        except (KeyError, TypeError, ValueError):
            continue
    return fallback


def merge_speech_and_ocr(
    utterances: list[dict], slides: list[dict], layout: bool = False
) -> tuple[str, dict[str, Any]]:
    """Return (source, {"transcript_words", "ocr_words", "slides_used", "element_units"}) for LED."""
    from ai_workers.modules.summarization.summarizer import normalize_slides

    spoken = [(u, (u.get("text") or "").strip()) for u in utterances]
    spoken = [(u, text) for u, text in spoken if text]
    transcript = " ".join(text for _, text in spoken)
    transcript_words = len(transcript.split())
    plain = (
        transcript,
        {"transcript_words": transcript_words, "ocr_words": 0, "slides_used": 0, "element_units": 0},
    )

    # Whole-video dedup by casefolded line, first occurrence wins: handles repeated footers
    # and slides that build up across several keyframes.
    seen: set[str] = set()
    per_slide: list[tuple[float, list[tuple[str, bool]]]] = []
    for slide in normalize_slides(slides):
        units = layout_units(slide) if layout else None
        if units is None:
            units = [(line, False) for line in _usable_lines(slide["ocr_text"])]
        fresh: list[tuple[str, bool]] = []
        for line, is_element in units:
            key = line.casefold()
            if key not in seen:
                seen.add(key)
                fresh.append((line, is_element))
        if fresh:
            per_slide.append((slide["start_seconds"], fresh))
    if not per_slide:
        return plain

    budget = int(transcript_words * MAX_OCR_SHARE)
    share = min(MAX_WORDS_PER_SLIDE, budget // len(per_slide))
    if share <= 0:
        return plain

    blocks: list[tuple[float, str]] = []
    ocr_words = 0
    element_units = 0
    for start, lines in per_slide:
        left = share - 1  # the "Slide:" prefix is a word too
        picked: list[str] = []
        for line, is_element in lines:
            words = line.split()
            if len(words) <= left:
                picked.append(line)
                left -= len(words)
                element_units += is_element
            elif is_element and left >= MIN_ELEMENT_WORDS:
                picked.append(" ".join(words[:left]))
                left = 0
                element_units += 1
        if picked:
            ocr_words += share - left  # lines plus prefix
            blocks.append((start, f"{SLIDE_PREFIX} {'. '.join(picked)}."))
    if not blocks:
        return plain

    parts: list[str] = []
    pending = iter(blocks)  # normalize_slides already sorted by start
    nxt = next(pending, None)
    last_start = 0.0
    for utterance, text in spoken:
        last_start = _utterance_start(utterance, last_start)
        while nxt is not None and nxt[0] <= last_start:
            parts.append(nxt[1])
            nxt = next(pending, None)
        parts.append(text)
    while nxt is not None:
        parts.append(nxt[1])
        nxt = next(pending, None)

    return " ".join(parts), {
        "transcript_words": transcript_words,
        "ocr_words": ocr_words,
        "slides_used": len(blocks),
        "element_units": element_units,
    }
