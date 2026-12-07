""" "Note que ça n'a pas marché": the previous exchange goes to the trial log (ticket P-08).

Recognised without the model, like "stop": the whole utterance must be one of the
phrases of `trial.words`, with or without the assistant's name. Anything longer goes on
("Note que la recette n'a pas marché avec du beurre" is a fact to remember).
"""

from __future__ import annotations

from jarvis.services.fast_intents.stop import is_command


def is_trial(text: str, lang: str, assistant_name: str) -> bool:
    return is_command(text, "trial.words", lang, assistant_name)
