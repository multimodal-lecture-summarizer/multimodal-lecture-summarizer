"""Summary delivery shared by the tib-summ-v2 benchmark and the application (byte-identical copies).

deliver(raw, word_cap) turns a raw model output into the text a user sees, with the reliability flags the
benchmark gates on. One rule, no generated text added:
  * split on sentence punctuation followed by whitespace, or on line breaks;
  * a last segment without terminal punctuation (the model stopped mid-sentence) is dropped when an earlier
    segment exists, and flagged truncated_tail;
  * keep the longest run of leading segments within word_cap; if not even the first fits, cut it at a word
    boundary and flag forced_cut;
  * repetition: some word 4-gram occurs at least 3 times in the delivered text;
  * underfill: fewer delivered words than 0.8 x word_cap.
Pure standard library: copy this file unchanged; both repositories check its hash against the protocol.
"""
from __future__ import annotations

import re
from collections import Counter

BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+|[\r\n]+")
TERMINATED = re.compile(r"[.!?。！？][\"'”’)\]]*$")
UNDERFILL_RATIO = 0.8
REPEAT_NGRAM = 4
REPEAT_COUNT = 3


def _segments(text: str) -> list[str]:
    return [s.strip() for s in BOUNDARY.split(text) if s and s.strip()]


def _repetition(words: list[str]) -> bool:
    grams = Counter(tuple(w.lower() for w in words[i:i + REPEAT_NGRAM]) for i in range(len(words) - REPEAT_NGRAM + 1))
    return any(n >= REPEAT_COUNT for n in grams.values())


def deliver(raw: str, word_cap: int) -> dict:
    """Delivered text plus flags; raises ValueError on an empty output or a non-positive cap."""
    if type(word_cap) is not int or word_cap < 1:
        raise ValueError("word_cap must be a positive integer")
    segments = _segments(raw or "")
    if not segments:
        raise ValueError("empty model output")
    raw_words = sum(len(s.split()) for s in segments)
    truncated_tail = not TERMINATED.search(segments[-1])
    if truncated_tail and len(segments) > 1:
        segments = segments[:-1]
    kept, used = [], 0
    for segment in segments:
        count = len(segment.split())
        if used + count > word_cap:
            break
        kept.append(segment)
        used += count
    forced_cut = not kept
    text = " ".join(segments[0].split()[:word_cap]) if forced_cut else " ".join(kept)
    words = text.split()
    return {
        "text": text,
        "raw_words": raw_words,
        "delivered_words": len(words),
        "word_cap": word_cap,
        "flags": {
            "truncated_tail": truncated_tail,
            "forced_cut": forced_cut,
            "repetition": _repetition(words),
            "underfill": len(words) < UNDERFILL_RATIO * word_cap,
        },
    }
