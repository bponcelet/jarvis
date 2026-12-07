"""Time and timers plugin (ticket P-05): the model asks, the locales confirm."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from jarvis.plugins.time_and_timers import create, spoken_duration
from jarvis.services.scheduler.timers import Timer, Timers, timer_speech
from jarvis.services.tool_hub.plugin import PluginServices, ToolContext
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.events import ToolStatus

CONTEXT = ToolContext(call_id="call_1", conversation_id="conv_1", profile_id=None, lang="fr")
NOW = datetime(2026, 12, 6, 17, 2, tzinfo=UTC)  # 18:02 in Brussels


async def no_ring(timer: Timer) -> None:
    pass


@pytest.fixture
async def timers() -> AsyncIterator[Timers]:
    clock = Timers(no_ring, ring_interval_s=10, ring_timeout_s=300)
    yield clock
    await clock.close()


def handlers(timers: Timers) -> dict[str, Any]:
    config = JarvisConfig(llm=LLMSettings(model="m"))
    return dict(create(PluginServices(config=config, timers=timers, clock=lambda: NOW)))


async def test_time_now_is_local_to_the_household(timers: Timers) -> None:
    outcome = await handlers(timers)["time.now"]({}, CONTEXT)
    assert outcome.status is ToolStatus.DONE and outcome.speech is None  # the model phrases it
    assert outcome.data["local_time"] == "2026-12-06T18:02"
    assert outcome.data["weekday"] == "Sunday"
    assert outcome.data["timezone"] == "Europe/Brussels"


async def test_starting_a_timer_is_confirmed_from_the_locales(timers: Timers) -> None:
    outcome = await handlers(timers)["timer.start"]({"label": "pâtes", "minutes": 10}, CONTEXT)
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "C'est parti pour 10 minutes, minuteur pâtes."
    ((timer, _),) = timers.active()
    assert (timer.label, timer.duration_s, timer.lang) == ("pâtes", 600, "fr")


@pytest.mark.parametrize(
    "arguments",
    [{"label": "pâtes"}, {"label": "", "minutes": 3}, {"label": "x", "minutes": 0},
     {"label": "x", "minutes": 100_000}, {"label": "x", "minutes": "dix"}],
)  # fmt: skip
async def test_bad_timer_arguments_are_refused(timers: Timers, arguments: dict[str, Any]) -> None:
    with pytest.raises((ValidationError, ValueError)):
        await handlers(timers)["timer.start"](arguments, CONTEXT)
    assert timers.active() == []


async def test_cancelling_a_timer(timers: Timers) -> None:
    tools = handlers(timers)
    await tools["timer.start"]({"label": "pâtes", "minutes": 10}, CONTEXT)

    outcome = await tools["timer.cancel"]({"label": "pâtes"}, CONTEXT)
    assert outcome.status is ToolStatus.DONE and outcome.speech == "Minuteur pâtes arrêté."
    missing = await tools["timer.cancel"]({"label": "riz"}, CONTEXT)
    assert missing.status is ToolStatus.FAILED
    assert missing.speech == "Je ne trouve pas de minuteur riz."


@pytest.mark.parametrize("label", ["minuteur", "Minuteur", "timer"])
async def test_a_timer_without_a_name_is_not_called_minuteur_minuteur(
    timers: Timers, label: str
) -> None:
    # "Mets un minuteur de 10 secondes": the model writes the generic word as the label.
    tools = handlers(timers)
    started = await tools["timer.start"]({"label": label, "minutes": 1 / 6}, CONTEXT)
    assert started.speech == "C'est parti pour 10 secondes."
    cancelled = await tools["timer.cancel"]({"label": "minuteur"}, CONTEXT)
    assert cancelled.status is ToolStatus.DONE and cancelled.speech == "Minuteur arrêté."
    missing = await tools["timer.cancel"]({"label": "minuteur"}, CONTEXT)
    assert missing.speech == "Je ne trouve pas de minuteur."


@pytest.mark.parametrize(
    ("label", "lang", "expected"),
    [("pâtes", "fr", "Le minuteur pâtes est terminé."),
     ("minuteur", "fr", "Le minuteur est terminé."),
     (" Minuterie ", "fr", "Le minuteur est terminé."),
     ("timer", "en", "The timer is done."),
     ("eggs", "en", "The eggs timer is done.")],
)  # fmt: skip
def test_timer_speech_names_only_real_names(label: str, lang: str, expected: str) -> None:
    assert timer_speech("done", label, lang) == expected


async def test_listing_timers_goes_back_to_the_model(timers: Timers) -> None:
    tools = handlers(timers)
    await tools["timer.start"]({"label": "riz", "minutes": 12}, CONTEXT)
    await tools["timer.start"]({"label": "pâtes", "minutes": 0.5}, CONTEXT)

    outcome = await tools["timer.list"]({}, CONTEXT)
    assert outcome.status is ToolStatus.DONE and outcome.speech is None
    assert [t["label"] for t in outcome.data["timers"]] == ["pâtes", "riz"]
    assert outcome.data["timers"][1]["remaining_s"] == pytest.approx(720, abs=2)


@pytest.mark.parametrize(
    ("seconds", "fr", "en"),
    [
        (1, "une seconde", "one second"),
        (30, "30 secondes", "30 seconds"),
        (60, "une minute", "one minute"),
        (90, "une minute et 30 secondes", "one minute and 30 seconds"),
        (600, "10 minutes", "10 minutes"),
        (3600, "une heure", "one hour"),
        (5400, "une heure et 30 minutes", "one hour and 30 minutes"),
        (7230, "2 heures", "2 hours"),  # seconds are not said with hours
    ],
)
def test_spoken_durations(seconds: int, fr: str, en: str) -> None:
    assert spoken_duration(seconds, "fr") == fr
    assert spoken_duration(seconds, "en") == en
