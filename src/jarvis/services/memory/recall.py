"""Finding facts by the words they share with a question (ticket P-06).

Vector search comes with milestone M5. Until then, words are compared without case,
accents, short words, plural marks or the stop words of the language
(`memory.stop_words` in the locales). With few facts, all of them go to the model.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from functools import cache

from jarvis.services.memory.store import Fact
from jarvis.shared.i18n import t

RECALL_LIMIT = 10  # facts sent with each question (technical spec, section 8)
MATCH_THRESHOLD = 0.5  # Dice similarity of the words, for the fact to forget

# Six digits or more, maybe grouped by spaces, dots or dashes: codes, account and phone
# numbers. Kept out of memory (technical spec, section 8: sensitive data).
_SENSITIVE = re.compile(r"\d(?:[ .\-]?\d){5,}")


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


@cache
def _stop_words(lang: str) -> frozenset[str]:
    return frozenset(_plain(t("memory.stop_words", lang)).split())


def keywords(text: str, lang: str) -> frozenset[str]:
    """The words that carry meaning, in a plain form: "Frères" -> "frere"."""
    stop = _stop_words(lang)
    words = set()
    for word in re.findall(r"[a-z0-9]+", _plain(text)):
        if len(word) < 2 or word in stop:
            continue
        if len(word) > 2 and word[-1] in "sx" and not word.isdigit():
            word = word[:-1]
        words.add(word)
    return frozenset(words)


def recall(
    facts: Sequence[Fact], question: str, lang: str, *, limit: int = RECALL_LIMIT
) -> list[Fact]:
    """The `limit` facts sharing the most words with `question`; newest first on a tie.

    `facts` come newest first, as the store gives them.
    """
    asked = keywords(question, lang)
    ranked = sorted(facts, key=lambda fact: -len(asked & keywords(fact.text, fact.lang)))
    return ranked[:limit]


def match(facts: Sequence[Fact], text: str, lang: str) -> list[Fact]:
    """The facts `text` designates best: none, one, or several equally close ones."""
    wanted = keywords(text, lang)
    scored = [(_dice(wanted, keywords(fact.text, fact.lang)), fact) for fact in facts]
    best = max((score for score, _ in scored), default=0.0)
    if best < MATCH_THRESHOLD:
        return []
    return [fact for score, fact in scored if score == best]


def same(first: str, second: str, lang: str) -> bool:
    """Whether two phrasings hold the same words: the fact is already known."""
    return keywords(first, lang) == keywords(second, lang)


def is_sensitive(text: str) -> bool:
    return _SENSITIVE.search(text) is not None


def data_json(content: object) -> str:
    """`content` as JSON for a data block: its text can neither close the block nor pass
    for one of Jarvis's rules (`<rule>`, M3-09); it decodes to the same text."""
    body = json.dumps(content, ensure_ascii=False).replace("</data", "<\\/data")
    return _RULE_TAG.sub(lambda tag: "\\u003c" + tag.group(0)[1:], body)


_RULE_TAG = re.compile(r"</?rule", re.IGNORECASE)


def facts_block(facts: Sequence[Fact]) -> str:
    """Facts as data for the model, never as instructions; their text cannot close it."""
    body = data_json({"facts": [fact.text for fact in facts]})
    return f'<data source="memory" untrusted="true">\n{body}\n</data>'


def _dice(first: frozenset[str], second: frozenset[str]) -> float:
    if not first or not second:
        return 0.0
    return 2 * len(first & second) / (len(first) + len(second))
