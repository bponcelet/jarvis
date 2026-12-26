"""Time and timers plugin (tickets P-05, M2-03): the model asks, the locales confirm."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from jarvis.plugins.time_and_timers import create, spoken_duration
from jarvis.services.scheduler.timers import Timer, Timers, TimerStore, timer_speech
from jarvis.services.tool_hub.plugin import PluginEvent, PluginServices, ToolContext
from jarvis.shared.config import JarvisConfig, LLMSettings, TimerSettings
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


# M2-03: the plugin's own timers, as in its process: rings are events, kept in SQLite.

FAST = TimerSettings.model_construct(ring_interval_s=0.05, ring_timeout_s=10.0)


class Published:
    def __init__(self) -> None:
        self.events: list[PluginEvent] = []

    async def __call__(self, event: PluginEvent) -> None:
        self.events.append(event)


async def until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    """Wait for `condition`, a bounded time: CI machines are slow (SQLite commits)."""
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)


async def own(tmp_path: Path, published: Published) -> tuple[dict[str, Any], PluginServices]:
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST)
    services = PluginServices(config=config, publish=published, data_dir=tmp_path)
    tools = dict(create(services))
    for start in services.on_start:
        await start()
    return tools, services


async def stopped(services: PluginServices) -> None:
    for stop in services.on_stop:
        await stop()


async def test_a_ring_is_an_event_and_stop_names_its_ring_id(tmp_path: Path) -> None:
    published = Published()
    tools, services = await own(tmp_path, published)
    try:
        await tools["timer.start"]({"label": "pâtes", "minutes": 0.01}, CONTEXT)
        assert published.events == []
        await until(lambda: len(published.events) >= 2)  # after 1 s, every 50 ms
        rings = [event for event in published.events if event.kind == "ring"]
        assert len(rings) >= 2 and len({event.event_id for event in rings}) == len(rings)
        ring = rings[0]
        assert (ring.message, ring.values, ring.lang) == ("timer.done", {"name": "pâtes"}, "fr")
        assert ring.speech() == "Le minuteur pâtes est terminé."

        other = await tools["timer.stop"]({"ring_ids": ["timer_unknown"]}, CONTEXT)
        assert other.status is ToolStatus.DONE and other.speech is None  # nothing to say
        outcome = await tools["timer.stop"]({"ring_ids": [ring.ring_id]}, CONTEXT)
        assert outcome.status is ToolStatus.DONE and outcome.speech == "Minuteur pâtes arrêté."
        count = len(published.events)
        await asyncio.sleep(0.15)
        assert len(published.events) == count
        store = TimerStore(tmp_path / "timers.sqlite3")
        assert store.all() == []
        store.close()
    finally:
        await stopped(services)


async def test_running_timers_survive_the_plugin_s_restart(tmp_path: Path) -> None:
    tools, services = await own(tmp_path, Published())
    await tools["timer.start"]({"label": "riz", "minutes": 12}, CONTEXT)
    await stopped(services)  # a crash keeps the file as it is: each change is committed

    tools, services = await own(tmp_path, Published())
    try:
        listed = await tools["timer.list"]({}, CONTEXT)
        (timer,) = listed.data["timers"]
        assert timer["label"] == "riz" and timer["remaining_s"] == pytest.approx(720, abs=3)
    finally:
        await stopped(services)


async def test_a_timer_that_ended_meanwhile_rings_late_or_is_reported_missed(
    tmp_path: Path,
) -> None:
    store = TimerStore(tmp_path / "timers.sqlite3")
    now = time.time()
    store.save(Timer("œufs", 60, "fr", ends_at=now - 60))  # 1 min ago: rings late
    store.save(Timer("minuteur", 60, "fr", ends_at=now - 1200))  # 20 min ago: missed
    store.close()
    published = Published()
    _, services = await own(tmp_path, published)
    try:
        await until(lambda: len({event.kind for event in published.events}) == 2)
        said = {(event.kind, event.speech()) for event in published.events}
        assert ("ring", "Le minuteur œufs s'est terminé pendant que j'étais indisponible.") in said
        assert (
            "message",
            "Un minuteur s'est terminé pendant que j'étais indisponible, il y a plus de dix "
            "minutes.",
        ) in said
    finally:
        await stopped(services)


def test_in_this_process_the_plugin_needs_timers_or_events() -> None:
    with pytest.raises(ValueError, match="events"):
        create(PluginServices(config=JarvisConfig(llm=LLMSettings(model="m"))))


async def test_after_a_restart_a_ringing_timer_rings_on_under_new_event_ids(
    tmp_path: Path,
) -> None:
    # Jarvis drops repeated event ids: a restarted process must not reuse them, and a
    # timer it was ringing goes on, as "done", not "late" (review of M2-03).
    first = Published()
    tools, services = await own(tmp_path, first)
    await tools["timer.start"]({"label": "pâtes", "minutes": 0.01}, CONTEXT)
    await until(lambda: bool(first.events))  # it rings after 1 s
    await stopped(services)
    second = Published()
    _, services = await own(tmp_path, second)
    try:
        await until(lambda: bool(second.events))
        assert first.events and second.events
        assert {e.event_id for e in first.events}.isdisjoint(e.event_id for e in second.events)
        assert {e.ring_id for e in second.events} == {first.events[0].ring_id}
        assert {e.message for e in second.events} == {"timer.done"}
    finally:
        await stopped(services)


async def test_export_and_erase_cover_the_person_s_timers(tmp_path: Path) -> None:
    tools, services = await own(tmp_path, Published())
    mine = ToolContext(call_id="c", conversation_id="c", profile_id="p_1", lang="fr")
    try:
        await tools["timer.start"]({"label": "riz", "minutes": 12}, mine)
        await tools["timer.start"]({"label": "pâtes", "minutes": 9}, CONTEXT)  # no owner
        exported = await tools["timer.export"]({"profile_id": "p_1"}, CONTEXT)
        labels = sorted(timer["label"] for timer in exported.data["timers"])
        assert labels == ["pâtes", "riz"]  # an export shows the household's too
        riz = next(timer for timer in exported.data["timers"] if timer["label"] == "riz")
        assert riz["lang"] == "fr" and riz["ends_at"].endswith("+00:00")
        erased = await tools["timer.erase"]({"profile_id": "p_1"}, CONTEXT)
        assert erased.status is ToolStatus.DONE and erased.data == {"erased": 1}
        listed = (await tools["timer.list"]({}, CONTEXT)).data["timers"]
        assert [timer["label"] for timer in listed] == ["pâtes"]  # the household's stays
        store = TimerStore(tmp_path / "timers.sqlite3")
        assert [timer.label for timer in store.all()] == ["pâtes"]
        store.close()
    finally:
        await stopped(services)


async def test_a_data_command_erases_the_stored_timers(tmp_path: Path) -> None:
    # `jarvis profile erase` starts the plugin without restoring its timers (`data_only`):
    # only the file knows them, and the erasure must reach it, and count them.
    tools, services = await own(tmp_path, Published())
    mine = ToolContext(call_id="c", conversation_id="c", profile_id="p_1", lang="fr")
    await tools["timer.start"]({"label": "riz", "minutes": 12}, mine)
    theirs = ToolContext(call_id="c", conversation_id="c", profile_id="p_2", lang="fr")
    await tools["timer.start"]({"label": "pâtes", "minutes": 12}, theirs)
    await tools["timer.start"]({"label": "four", "minutes": 12}, CONTEXT)  # no owner
    await stopped(services)
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST)
    services = PluginServices(config=config, publish=Published(), data_dir=tmp_path, data_only=True)
    tools = dict(create(services))  # not started: nothing restored
    try:
        erased = await tools["timer.erase"]({"profile_id": "p_1"}, CONTEXT)
        assert erased.data == {"erased": 1}
    finally:
        await stopped(services)
    store = TimerStore(tmp_path / "timers.sqlite3")
    assert sorted(timer.label for timer in store.all()) == ["four", "pâtes"]  # not theirs
    store.close()


@pytest.mark.parametrize(
    "content", [b"not a database at all" * 100, b"SQLite format 3\x00" + b"\xff" * 4000]
)
async def test_a_damaged_timers_file_is_deleted_and_the_timers_still_work(
    tmp_path: Path, content: bytes
) -> None:
    (tmp_path / "timers.sqlite3").write_bytes(content)
    tools, services = await own(tmp_path, Published())
    try:
        started = await tools["timer.start"]({"label": "riz", "minutes": 12}, CONTEXT)
        assert started.status is ToolStatus.DONE
        assert [path.name for path in tmp_path.iterdir()] == ["timers.sqlite3"]  # no copy
    finally:
        await stopped(services)


async def test_stopping_many_timers_fits_the_result_envelope(timers: Timers) -> None:
    tools = handlers(timers)
    ids = set()
    for index in range(30):
        ids.add(timers.start(f"minuteur numéro {index} de la cuisine", 0.01, "fr").id)
    await asyncio.sleep(0.05)
    outcome = await tools["timer.stop"]({"ring_ids": sorted(ids)}, CONTEXT)
    assert outcome.status is ToolStatus.DONE and outcome.speech is not None
    assert len(outcome.speech) <= 500 and len(outcome.data["stopped"]) == 30


async def test_a_file_from_before_rang_at_is_migrated_and_keeps_its_timers(tmp_path: Path) -> None:
    db = sqlite3.connect(tmp_path / "timers.sqlite3")
    with db:
        db.execute(
            "CREATE TABLE timer (id TEXT PRIMARY KEY, label TEXT NOT NULL, lang TEXT NOT NULL, "
            "duration_s REAL NOT NULL, ends_at REAL NOT NULL)"
        )
        db.execute(
            "INSERT INTO timer VALUES ('timer_old', 'riz', 'fr', 720, ?)", (time.time() + 600,)
        )
    db.close()
    tools, services = await own(tmp_path, Published())
    try:
        (timer,) = (await tools["timer.list"]({}, CONTEXT)).data["timers"]
        assert timer["label"] == "riz"
    finally:
        await stopped(services)


async def test_cancelling_the_timer_cancels_the_only_one_even_named(tmp_path: Path) -> None:
    tools, services = await own(tmp_path, Published())
    try:
        await tools["timer.start"]({"label": "pâtes", "minutes": 10}, CONTEXT)
        outcome = await tools["timer.cancel"]({"label": "minuteur"}, CONTEXT)
        assert outcome.status is ToolStatus.DONE and outcome.speech == "Minuteur pâtes arrêté."
        await tools["timer.start"]({"label": "pâtes", "minutes": 10}, CONTEXT)
        await tools["timer.start"]({"label": "riz", "minutes": 12}, CONTEXT)
        outcome = await tools["timer.cancel"]({"label": "minuteur"}, CONTEXT)
        assert outcome.status is ToolStatus.FAILED  # two timers: which one is not guessed
    finally:
        await stopped(services)
