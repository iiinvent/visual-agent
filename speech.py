"""Split streaming LLM text into TTS-friendly speech chunks."""

from __future__ import annotations

import re

# Period after these is not a sentence end (case-insensitive word before the dot).
_ABBREV_RE = re.compile(
    r"\b(?:"
    r"Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|eg|ie|approx|dept|est|govt|ltd|inc|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|"
    r"Mon|Tue|Wed|Thu|Fri|Sat|Sun"
    r")\.\s*$",
    re.IGNORECASE,
)

def _is_decimal_dot(text: str, index: int) -> bool:
    """True if dot at index is a decimal separator (e.g. 3.14, R10.50)."""
    if text[index] != ".":
        return False
    if index == 0:
        return False
    if not text[index - 1].isdigit():
        return False
    j = index + 1
    while j < len(text) and text[j].isspace():
        j += 1
    return j < len(text) and text[j].isdigit()


def _is_abbreviation_dot(text: str, index: int) -> bool:
    if text[index] != ".":
        return False
    prefix = text[: index + 1]
    return bool(_ABBREV_RE.search(prefix))


def _find_sentence_end(text: str) -> int:
    """
    Return inclusive index of the last character of a sentence boundary, or -1.
    """
    i = 0
    while i < len(text):
        ch = text[i]
        if ch not in ".!?":
            i += 1
            continue

        if ch == ".":
            if _is_decimal_dot(text, i) or _is_abbreviation_dot(text, i):
                i += 1
                continue

        # Consume run of . ! ?
        end = i
        while end + 1 < len(text) and text[end + 1] in ".!?":
            end += 1

        # Require boundary: end of buffer or whitespace after punctuation
        after = end + 1
        if after >= len(text) or text[after].isspace():
            return end

        # Punctuation glued to next word (e.g. typo "word.Next") — not a boundary
        i = end + 1
    return -1


def _normalize_chunk(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


class SpeechChunker:
    """Accumulate streamed tokens and emit complete sentences for TTS."""

    def __init__(self):
        self._buffer = ""

    def push(self, text: str) -> list[str]:
        if text:
            self._buffer += text
        return self._drain(flush_remainder=False)

    def flush(self) -> list[str]:
        return self._drain(flush_remainder=True)

    def _drain(self, *, flush_remainder: bool) -> list[str]:
        chunks: list[str] = []
        while self._buffer:
            end = _find_sentence_end(self._buffer)
            if end == -1:
                break

            raw = self._buffer[: end + 1]
            remainder = self._buffer[end + 1 :]
            self._buffer = (
                remainder
                if remainder[:1].isspace()
                else remainder.lstrip()
            )

            chunk = _normalize_chunk(raw)
            if chunk:
                chunks.append(chunk)

        if flush_remainder and self._buffer.strip():
            chunk = _normalize_chunk(self._buffer)
            self._buffer = ""
            if chunk:
                chunks.append(chunk)

        return chunks
