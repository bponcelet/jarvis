"""Split the streamed LLM answer into sentences to speak, as soon as each is complete (P-04).

Speech synthesis works sentence by sentence, so the first sentence can play while the
model is still writing the next ones. A sentence is complete when its final punctuation
is followed by the start of the next one: until then "M." or "3." could still be an
abbreviation or a number. A long first sentence is cut at a comma, to speak sooner.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator

# Words that end with a dot without ending the sentence (lowercase, without the dot).
ABBREVIATIONS = frozenset(
    {"m", "mm", "mme", "mmes", "mlle", "mlles", "dr", "pr", "me", "st", "ste", "av", "bd",
     "env", "cf", "p", "ex", "vs", "etc", "n°", "no", "tél", "j.-c", "apr", "av. j.-c"}
)  # fmt: skip
CLOSERS = "»\"”')]"
# Final punctuation, closing quotes, then the first character of the next sentence: a
# closing quote may still be coming after a space ("bonjour. »").
_END = re.compile(
    r"(\.\.\.|[.!?…])((?:\s*[" + re.escape(CLOSERS) + r"])*)\s+(?=[^\s" + re.escape(CLOSERS) + "])"
)
_CLAUSE = re.compile(r"[,;:]\s")
_SPACE = re.compile(r"\s+")


class SentenceSplitter:
    """Accumulates streamed text and returns the sentences it completes.

    `first_clause_chars`: the first sentence is cut at its first comma, semicolon or
    colon past this length, so that the first audio does not wait for a long sentence.
    `max_chars`: text with no break at all is cut at a space before this length (the
    synthesizer has a phoneme limit).
    """

    def __init__(self, *, first_clause_chars: int = 20, max_chars: int = 300) -> None:
        self._buffer = ""
        self._first_clause_chars = first_clause_chars
        self._max_chars = max_chars
        self._emitted = False

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        out: list[str] = []
        while (sentence := self._next()) is not None:
            out.append(sentence)
        return [s for s in out if s]

    def flush(self) -> list[str]:
        """The rest of the text, at the end of the stream."""
        rest = _SPACE.sub(" ", self._buffer).strip()
        self._buffer = ""
        return [rest] if rest else []

    def _next(self) -> str | None:
        buffer = self._buffer
        newline = buffer.find("\n")
        end = self._sentence_end(buffer)
        if newline != -1 and (end is None or newline < end):
            end = newline
        if end is None and not self._emitted:
            end = self._clause_end(buffer)
        if end is None and len(buffer) > self._max_chars:
            space = buffer.rfind(" ", 0, self._max_chars)
            end = space if space > 0 else self._max_chars
        if end is None:
            return None
        sentence, self._buffer = buffer[:end], buffer[end:].lstrip()
        sentence = _SPACE.sub(" ", sentence).strip()
        if sentence:
            self._emitted = True
        return sentence

    def _sentence_end(self, buffer: str) -> int | None:
        for match in _END.finditer(buffer):
            if match.group(1) == "." and _is_abbreviation(buffer[: match.start()]):
                continue
            return match.end(2)
        return None

    def _clause_end(self, buffer: str) -> int | None:
        for match in _CLAUSE.finditer(buffer):
            if match.start() >= self._first_clause_chars:
                return match.start() + 1
        return None


def _is_abbreviation(before: str) -> bool:
    word = before.rsplit(None, 1)[-1] if before.strip() else ""
    word = word.lstrip("(«\"“'").lower()
    if word in ABBREVIATIONS:
        return True
    return len(word) == 1 and word.isalpha() and before.rstrip()[-1:].isupper()  # "J. Dupont"


_MARKUP = [
    (re.compile(r"https?://(?:www\.)?([^/\s]+)\S*?(?=[.,;:!?]?(?:\s|$))"), r"\1"),  # URL: its site
    (re.compile(r"^\s*(?:#+|[-*•]|\d+[.)])\s+", re.MULTILINE), ""),  # headings, list markers
    (re.compile(r"[*_`#]+"), ""),  # emphasis, code
]


def speakable(text: str) -> str:
    """Text as it should be read aloud: without Markdown, with URLs reduced to their site."""
    for pattern, replacement in _MARKUP:
        text = pattern.sub(replacement, text)
    return _SPACE.sub(" ", text).strip()


async def sentences(
    chunks: AsyncIterable[str], *, first_clause_chars: int = 20
) -> AsyncIterator[str]:
    """Speakable sentences from streamed text, each as soon as it is complete.

    Closing this stream early (barge-in) also closes `chunks`, which stops the model.
    """
    splitter = SentenceSplitter(first_clause_chars=first_clause_chars)
    try:
        async for chunk in chunks:
            for sentence in splitter.feed(chunk):
                if spoken := speakable(sentence):
                    yield spoken
        for sentence in splitter.flush():
            if spoken := speakable(sentence):
                yield spoken
    finally:
        aclose = getattr(chunks, "aclose", None)
        if aclose is not None:
            await aclose()
