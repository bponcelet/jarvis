""" "Stop" without the model (ticket P-05): stops a ringing timer at once."""

from __future__ import annotations

import pytest

from jarvis.services.fast_intents.stop import is_stop


@pytest.mark.parametrize(
    "text",
    ["Stop.", "stop !", "Jarvis, stop.", "Arrête.", "C'est bon !", "Ça suffit.", "Stop, Jarvis",
     "OK, merci.", "  STOP  ", "Ok, stop !", "OK, arrête."],
)  # fmt: skip
def test_stop_words(text: str) -> None:
    assert is_stop(text, "fr", "Jarvis")


@pytest.mark.parametrize(
    "text",
    [
        "Arrête le minuteur des pâtes.",
        "Stop ou encore ?",
        "Quelle heure est-il ?",
        "",
        "Jarvis",
        "Coupe le réveil.",
    ],  # only while it rings: `intent.stop_ringing` (M2-06)
)
def test_other_requests_go_to_the_model(text: str) -> None:
    assert not is_stop(text, "fr", "Jarvis")


def test_stop_words_come_from_the_language_of_the_utterance() -> None:
    assert is_stop("That's enough.", "en", "Jarvis")
    assert not is_stop("That's enough.", "fr", "Jarvis")


def test_the_assistant_name_is_the_household_choice() -> None:
    assert is_stop("Friday, stop.", "fr", "Friday")
