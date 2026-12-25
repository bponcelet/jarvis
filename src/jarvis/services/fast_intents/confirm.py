""" "Oui" or "non" to "je confirme ?", without the model (ticket M3-06).

Before an irreversible action, Jarvis restates it and asks; the answer is matched here,
never by the model. A yes (or a no) is the whole utterance, without the assistant's name,
made of one or more phrases of `confirm.yes_words` (`confirm.no_words`) in the language
of the utterance: "oui, vas-y, je confirme". Politeness (`confirm.filler_words`: "merci",
"s'il te plaît") may come with them, never alone. Anything else is neither: it cancels,
and is answered as a request of its own ("oui, mais ajoute du lait d'abord").
"""

from __future__ import annotations

from jarvis.services.fast_intents.stop import normalised
from jarvis.shared.i18n import t


def is_yes(text: str, lang: str, assistant_name: str) -> bool:
    return made_of(text, "confirm.yes_words", lang, assistant_name)


def is_no(text: str, lang: str, assistant_name: str) -> bool:
    return made_of(text, "confirm.no_words", lang, assistant_name)


def made_of(text: str, key: str, lang: str, assistant_name: str) -> bool:
    """Whether the utterance, without the assistant's name, is a run of phrases of `key`,
    with filler ("merci") between them, and at least one phrase of `key`."""
    phrases = _phrases(key, lang)
    filler = _phrases("confirm.filler_words", lang)
    name = normalised(assistant_name)
    words = [word for word in normalised(text).split() if word != name]
    # reached[i]: words[:i] are such a run; the value, whether it holds a phrase of `key`.
    reached: list[bool | None] = [False] + [None] * len(words)
    for start in range(len(words)):
        if reached[start] is None:
            continue
        for phrase, counts in [*((p, True) for p in phrases), *((p, False) for p in filler)]:
            if tuple(words[start : start + len(phrase)]) == phrase:
                end = start + len(phrase)
                reached[end] = bool(reached[end]) or bool(reached[start]) or counts
    return reached[-1] is True


def _phrases(key: str, lang: str) -> set[tuple[str, ...]]:
    return {tuple(normalised(phrase).split()) for phrase in t(key, lang).split("|")} - {()}
