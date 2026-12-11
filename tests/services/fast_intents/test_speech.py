"""What the fast path says for the time, the timers left (M2-04) and a list (M2-05)."""

from __future__ import annotations

import pytest

from jarvis.services.fast_intents.speech import list_speech, time_speech, timers_speech
from jarvis.shared.i18n import t


@pytest.mark.parametrize(
    ("local", "fr", "en"),
    [
        ("2026-12-08T08:00", "Il est 8 h.", "It's 8 o'clock."),
        ("2026-12-08T20:05", "Il est 20 h 05.", "It's 8:05."),
        ("2026-12-08T00:30", "Il est 0 h 30.", "It's 12:30."),
    ],
)
def test_the_time(local: str, fr: str, en: str) -> None:
    assert time_speech({"local_time": local}, {}, "fr") == fr
    assert time_speech({"local_time": local}, {}, "en") == en


def test_the_time_from_data_without_a_time_says_nothing() -> None:
    assert time_speech({}, {}, "fr") is None


DATA = {
    "timers": [{"label": "pâtes", "remaining_s": 595}, {"label": "minuteur", "remaining_s": 45}],
    "ringing": ["œufs"],
}


def test_every_timer_is_said_ringing_first_and_rounded_from_two_minutes() -> None:
    assert timers_speech(DATA, {"label": "all"}, "fr") == (
        "Le minuteur œufs sonne. Il reste 10 minutes sur le minuteur pâtes. "
        "Il reste 45 secondes sur le minuteur."
    )


def test_only_the_timer_asked_about() -> None:
    assert (
        timers_speech(DATA, {"label": "Pâtes"}, "fr")
        == "Il reste 10 minutes sur le minuteur pâtes."
    )
    assert timers_speech(DATA, {"label": "riz"}, "fr") == "Je ne trouve pas de minuteur riz."
    assert timers_speech(DATA, {"label": "minuteur"}, "fr").startswith("Le minuteur œufs sonne.")


def test_no_timer() -> None:
    assert timers_speech({"timers": [], "ringing": []}, {"label": "all"}, "en") == t(
        "fast.no_timer", "en"
    )


def shopping(*items: str, exists: bool = True) -> dict[str, object]:
    return {"list": "courses", "exists": exists, "items": list(items), "lists": ["courses"]}


@pytest.mark.parametrize(
    ("items", "said"),
    [
        (("lait",), "Sur la liste courses : lait."),
        (("lait", "pain"), "Sur la liste courses : lait et pain."),
        (("lait", "pain", "œufs"), "Sur la liste courses : lait, pain et œufs."),
        ((), "La liste courses est vide."),
    ],
)
def test_a_list_is_read(items: tuple[str, ...], said: str) -> None:
    assert list_speech(shopping(*items), {"list": "courses"}, "fr") == said


def test_a_long_list_is_read_in_part() -> None:
    items = [f"article {n}" for n in range(14)]
    said = list_speech(shopping(*items), {"list": "courses"}, "fr")
    assert said == ("Sur la liste courses : " + ", ".join(items[:10]) + ", et 4 de plus.")


def test_a_missing_list_is_said_missing() -> None:
    data = shopping(exists=False) | {"list": "bricolage"}
    assert list_speech(data, {"list": "bricolage"}, "fr") == "Je n'ai pas de liste bricolage."


def test_a_list_in_english() -> None:
    data = {"list": "shopping", "exists": True, "items": ["milk", "bread"], "lists": []}
    assert list_speech(data, {}, "en") == "On the shopping list: milk and bread."
