"""Remove what allenai/led-large-16384-arxiv writes that is not a summary of the lecture.

The model was fine-tuned on arXiv papers. When it has said what it can (or is held open by
LED_MIN_NEW_TOKENS) it continues the way a paper abstract does: keyword lists, subject
classification codes, PACS numbers, "comments : 10 pages", citation and figure references,
@xmath placeholders. It also copies the "Slide:" marker of the OCR lines interleaved in its input,
and it writes tokenizer spacing ("word , word .") with lowercase sentence starts.
"""

from __future__ import annotations

import re

# Paper metadata only ever follows the abstract, so everything from the first marker on is dropped.
_METADATA_TAIL = re.compile(
    r"""(?ix)
    (?:^|(?<=[\s*.;,+(]))
    (?:
        key\s*-?\s*words? | index\s+terms | general\s+terms
      | pacs(?:\s+(?:numbers?|codes?))? | (?:ams|msc)\s+\d{4}
      | (?:(?:ams|msc|jel|acm|mathematics)\s+)?subject\s+classifications?(?:\s*\(\s*\d{4}\s*\))?
      | (?:ams|msc|jel|acm)\s+classifications?(?:\s*\(\s*\d{4}\s*\))?
      | ccs\s+concepts | journal\s*-?\s*ref(?:erence)? | report\s+(?:no|number)
      | corresponding\s+author | e\s*-?\s*mail(?:\s+address(?:es)?)?
    )
    \s*:
    | \bcomments\s*:\s*\d
    | \*\s*corresponding\s+author
    | \b\d+\s+pages?\s*,\s*\d+\s+(?:figures?|tables?)
    | \b(?:received|submitted)\s*:?\s*\d{1,2}\s+[a-z]+\s+\d{4}
    """
)
_URL_OR_EMAIL = re.compile(r"(?i)\bhttps?://\S+|\bwww\.\S+|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# LED-arxiv placeholders for formulas and citations (@xmath0, @xcite).
_PLACEHOLDER = re.compile(r"(?i)@x(?:math|cite)\d*")
# Citation and cross-reference brackets: "[ 12 ]", "[ 1 , 3 - 5 ]", "[ fig : setup ]", "[ eq1 ]".
_BRACKET_REF = re.compile(r"\[\s*(?:[\d\s,;\-]+|(?:fig|tab|eq|sec|app)[^\]]{0,30})\s*\]", re.I)
# Sentences about the paper's own layout rather than the lecture.
_PAPER_LAYOUT = re.compile(
    r"""(?ix)
    \b(?:this|the)\s+(?:paper|article|manuscript)\s+is\s+(?:organized|structured)\b
  | \bthe\s+rest\s+of\s+(?:this|the)\s+(?:paper|article)\b
  | \bin\s+(?:the\s+)?(?:next|following|last|previous)?\s*sections?\s+[\divx]+\b
  | \b(?:sec|secs|eq|eqs|fig|figs|tab|ref|refs)\s*\.?\s*[(\[]?\s*\d
  | \b(?:see|in)\s+(?:the\s+)?appendix\b
  | \b(?:figure|table|equation)\s+\d+\s*(?:shows|presents|lists)\b
    """
)
# The marker merge_speech_and_ocr puts before slide text; what follows it is copied OCR.
_SLIDE_ECHO = re.compile(r"(?i)\bslide\s*:")
_SYMBOL_TOKEN = re.compile(r"(?<!\S)[*+#=~^|_•·§†‡]+(?!\S)")
_EMPTY_BRACKETS = re.compile(r"[(\[{]\s*[,;:.\-]*\s*[)\]}]")
_SENTENCE_END = re.compile(r"(?<=[.!?][\"')\]])\s+|(?<=[.!?])\s+")
_TERMINATED = re.compile(r"[.!?][\"')\]]*$")
_ABBREVIATION_DOT = re.compile(r"(?i)\b(figs?|eqs?|secs?|tab|refs?|e\.g|i\.e|et al|vs|cf|approx)\.\s+")
# A removed URL or reference can leave "available online at." behind.
_DANGLING_END = re.compile(r"(?i)(?:[\s,;:]+(?:at|via|from|of|to|and|or|the|a|an|with|for))+\s*([.!?])$")
_MIN_SENTENCE_WORDS = 2


def _normalize_spacing(text: str) -> str:
    """Tokenizer spacing to plain text: "word , word ." -> "word, word.", "hash - based" -> "hash-based"."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?<=[^\W\d_]) - (?=[^\W\d_])", "-", text)
    text = re.sub(r"\s+([,.;:!?%)\]}])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", text)
    text = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', text)
    text = re.sub(r'([.!?,])\s+"(?=\s|$)', r'\1"', text)  # 'problems. "' -> 'problems."'
    text = re.sub(r"(?i)\b([^\W\d_]+)(?:\s+\1\b)+", r"\1", text)  # "in in the" -> "in the"
    text = re.sub(r"([,;:])(?=[^\s\d])", r"\1 ", text)  # "work:the" -> "work: the"
    text = re.sub(r"([,;:.])\1+", r"\1", text)
    return text.strip()


def _capitalize(sentence: str) -> str:
    for index, char in enumerate(sentence):
        if char.isalpha():
            return sentence[:index] + char.upper() + sentence[index + 1:]
    return sentence


def clean_led_output(text: str) -> tuple[str, list[str]]:
    """Return the cleaned summary and the kinds of material removed (for the log)."""
    removed: list[str] = []

    def strip(pattern: re.Pattern, value: str, reason: str, repl: str = " ") -> str:
        value, count = pattern.subn(repl, value)
        if count:
            removed.append(reason)
        return value

    tail = _METADATA_TAIL.search(text or "")
    if tail:
        text = text[: tail.start()]
        removed.append("metadata_tail")
    text = strip(_URL_OR_EMAIL, text or "", "url_or_email")
    text = strip(_BRACKET_REF, text, "reference")
    text = _normalize_spacing(text)
    # Abbreviation dots ("fig. 2", "e.g. a") are not sentence ends.
    text = _ABBREVIATION_DOT.sub(lambda m: m.group(1).replace(".", "") + " ", text)

    kept: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if _PLACEHOLDER.search(sentence):
            removed.append("placeholder")
            continue
        if _PAPER_LAYOUT.search(sentence):
            removed.append("paper_layout")
            continue
        echo = _SLIDE_ECHO.search(sentence)
        if echo:
            removed.append("slide_echo")
            sentence = sentence[: echo.start()].rstrip(" ,;:-")
            if len(sentence.split()) < _MIN_SENTENCE_WORDS:
                continue
            sentence += "."
        sentence = _SYMBOL_TOKEN.sub(" ", sentence)
        sentence = _EMPTY_BRACKETS.sub(" ", sentence)
        sentence = _normalize_spacing(sentence).strip(" ,;:-")
        sentence = _DANGLING_END.sub(r"\1", sentence)
        words = re.findall(r"[^\W\d_]{2,}", sentence)
        if len(words) < _MIN_SENTENCE_WORDS:
            if sentence:
                removed.append("fragment")
            continue
        kept.append(_capitalize(sentence))

    # The tail cut leaves the last sentence open; sentence_prefix drops it only when another exists.
    if kept and not _TERMINATED.search(kept[-1]) and tail:
        kept[-1] = kept[-1].rstrip(" ,;:-") + "."
    return " ".join(kept), sorted(set(removed), key=removed.index)
