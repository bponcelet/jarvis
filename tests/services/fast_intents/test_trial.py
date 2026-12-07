""" "Note que ça n'a pas marché", recognised without the model (ticket P-08)."""

from __future__ import annotations

import pytest

from jarvis.services.fast_intents.trial import is_trial


@pytest.mark.parametrize(
    "said",
    [
        "Jarvis, note que ça n'a pas marché.",
        "Note que ça n" + chr(0x2019) + "a pas marché !",  # Whisper's typographic apostrophe
        "Ça n'a pas marché.",
        "Note que ça a pas marché.",  # spoken French drops the "ne"
        "Ça n'a pas fonctionné, Jarvis.",
        "Ce n'est pas ce que j'attendais.",
    ],
)
def test_the_trial_command(said: str) -> None:
    assert is_trial(said, "fr", "Jarvis")


@pytest.mark.parametrize(
    "said",
    [
        "Note que la recette n'a pas marché avec du beurre.",  # a fact to remember
        "Pourquoi ça n'a pas marché ?",
        "Note que",
        "",
    ],
)
def test_other_requests_go_on(said: str) -> None:
    assert not is_trial(said, "fr", "Jarvis")


def test_english_and_another_name() -> None:
    assert is_trial("Alfred, note that that didn't work.", "en", "Alfred")
    assert is_trial("That didn't work.", "en", "Alfred")
