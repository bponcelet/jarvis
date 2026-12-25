"""The answer to "je confirme ?" (ticket M3-06): a small grammar from the locales."""

from __future__ import annotations

import pytest

from jarvis.services.fast_intents.confirm import is_no, is_yes


@pytest.mark.parametrize(
    "text",
    ["Oui.", "Oui !", "Ouais.", "Vas-y.", "Vas y", "Je confirme.", "Oui, vas-y.",
     "Oui, vas-y, je confirme.", "Jarvis, oui.", "Oui oui, d'accord.", "OK.", "Fais-le."],
)  # fmt: skip
def test_yes(text: str) -> None:
    assert is_yes(text, "fr", "Jarvis") and not is_no(text, "fr", "Jarvis")


@pytest.mark.parametrize(
    "text",
    ["Non.", "Non merci.", "Annule.", "Laisse tomber.", "Non, annule.", "Surtout pas !",
     "Non, finalement non.", "Jarvis, non."],
)  # fmt: skip
def test_no(text: str) -> None:
    assert is_no(text, "fr", "Jarvis") and not is_yes(text, "fr", "Jarvis")


@pytest.mark.parametrize(
    "text",
    ["Oui, mais ajoute du lait d'abord.", "Non, oui.", "Quelle heure est-il ?", "", "Jarvis",
     "Oui pour la liste de la cuisine.", "Ouistiti."],
)  # fmt: skip
def test_anything_else_is_neither(text: str) -> None:
    # It cancels, and is answered as a request of its own.
    assert not is_yes(text, "fr", "Jarvis") and not is_no(text, "fr", "Jarvis")


def test_the_words_come_from_the_language_of_the_utterance() -> None:
    assert is_yes("Yes, go ahead.", "en", "Jarvis") and is_no("No, cancel that.", "en", "Jarvis")
    assert not is_yes("Yes, go ahead.", "fr", "Jarvis")


def test_the_assistant_name_is_the_household_choice() -> None:
    assert is_yes("Friday, oui.", "fr", "Friday") and not is_yes("Friday, oui.", "fr", "Jarvis")


def test_the_sentence_a_guest_is_asked_for_is_a_yes() -> None:
    assert is_yes("Oui, je confirme, c'est d'accord, tu peux y aller.", "fr", "Jarvis")
    assert is_yes("Yes, I confirm, that's fine, you can go ahead.", "en", "Jarvis")
