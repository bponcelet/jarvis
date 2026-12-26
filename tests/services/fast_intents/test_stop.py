""" "Stop" without the model (ticket P-05): stops a ringing timer at once."""

from __future__ import annotations

import pytest

from jarvis.services.fast_intents.stop import is_stop, is_stop_all, normalised
from jarvis.shared.i18n import t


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


# "Stop everything" (M3-07): a whole utterance of its own, told from plain "stop".


@pytest.mark.parametrize(
    "text",
    ["Arrête tout.", "Jarvis, arrête tout !", "arrête-tout", "Arrêtez tout.", "Stop tout.",
     "On arrête tout.", "Arrête tout, Jarvis."],
)  # fmt: skip
def test_stop_everything_words(text: str) -> None:
    assert is_stop_all(text, "fr", "Jarvis") and not is_stop(text, "fr", "Jarvis")


@pytest.mark.parametrize(
    "text",
    ["Arrête.", "Stop.", "Arrête tout de suite.", "Arrête tous les minuteurs.",
     "Arrête toutes les alarmes.", "Arrête le minuteur.", "Tout."],
)  # fmt: skip
def test_other_words_do_not_stop_everything(text: str) -> None:
    assert not is_stop_all(text, "fr", "Jarvis")


def test_stop_everything_in_english() -> None:
    assert is_stop_all("Jarvis, stop everything.", "en", "Jarvis")
    assert not is_stop_all("Stop everything.", "fr", "Jarvis")


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_stop_and_stop_everything_share_no_phrase(lang: str) -> None:
    stop = {normalised(p) for p in t("intent.stop", lang).split("|")}
    everything = {normalised(p) for p in t("intent.stop_all", lang).split("|")}
    assert everything and not stop & everything
