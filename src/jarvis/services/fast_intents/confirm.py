""" "Oui" or "non" to "je confirme ?", without the model (ticket M3-06).

Before an irreversible action, Jarvis restates it and asks; the answer is matched here,
never by the model. A yes (or a no) is the whole utterance, without the assistant's name,
made of one or more phrases of `confirm.yes_words` (`confirm.no_words`) in the language
of the utterance: "oui, vas-y, je confirme". Anything else is neither: it cancels, and is
answered as a request of its own ("oui, mais ajoute du lait d'abord").
"""

from __future__ import annotations

from jarvis.services.fast_intents.stop import normalised
from jarvis.shared.i18n import t


def is_yes(text: str, lang: str, assistant_name: str) -> bool:
    return made_of(text, "confirm.yes_words", lang, assistant_name)


def is_no(text: str, lang: str, assistant_name: str) -> bool:
    return made_of(text, "confirm.no_words", lang, assistant_name)


def made_of(text: str, key: str, lang: str, assistant_name: str) -> bool:
    """Whether the utterance, without the assistant's name, is a run of phrases of `key`."""
    phrases = {tuple(normalised(phrase).split()) for phrase in t(key, lang).split("|")} - {()}
    name = normalised(assistant_name)
    words = [word for word in normalised(text).split() if word != name]
    reached = [True] + [False] * len(words)  # reached[i]: words[:i] are phrases of `key`
    for start in range(len(words)):
        if reached[start]:
            for phrase in phrases:
                if tuple(words[start : start + len(phrase)]) == phrase:
                    reached[start + len(phrase)] = True
    return bool(words) and reached[-1]
