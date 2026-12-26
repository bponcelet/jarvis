""" "Stop" without the model (ticket P-05; technical spec, section 4: fast path).

A whole utterance made of a stop word ("Stop.", "Jarvis, arrête !") stops a ringing
timer at once, without waiting for the model. The words come from the locales
(`intent.stop`), in the language of the utterance; anything longer goes to the model
("arrête le minuteur des pâtes" is a tool call).
"""

from __future__ import annotations

import re

from jarvis.shared.i18n import t

APOSTROPHE = chr(0x2019)  # Whisper may write a typographic apostrophe
_NOT_A_WORD = re.compile(rf"[^\w'{APOSTROPHE}-]+")


def normalised(text: str) -> str:
    return " ".join(_NOT_A_WORD.sub(" ", text.casefold().replace(APOSTROPHE, "'")).split())


def is_stop(text: str, lang: str, assistant_name: str) -> bool:
    return is_command(text, "intent.stop", lang, assistant_name)


def is_stop_all(text: str, lang: str, assistant_name: str) -> bool:
    """ "Arrête tout" (M3-07): a whole utterance of `intent.stop_all`, never one of
    `intent.stop` ("arrête tout de suite" is plain "stop" for the model)."""
    return is_command(text, "intent.stop_all", lang, assistant_name)


def is_command(text: str, key: str, lang: str, assistant_name: str) -> bool:
    """Whether the whole utterance, without the assistant's name, is a phrase of `key`."""
    phrases = {normalised(phrase) for phrase in t(key, lang).split("|")}
    name = normalised(assistant_name)
    spoken = [word for word in normalised(text).split() if word != name]
    return bool(spoken) and " ".join(spoken) in phrases
