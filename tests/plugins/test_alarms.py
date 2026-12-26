"""Alarms in the timers plugin (ticket M2-06), on a fake clock."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from jarvis.plugins.time_and_timers import create
from jarvis.services.scheduler.alarms import AlarmError, alarm_moment, spoken_clock
from jarvis.services.scheduler.timers import Timer, Timers
from jarvis.services.tool_hub.plugin import PluginEvent, PluginServices, ToolContext
from jarvis.shared.config import JarvisConfig, LLMSettings, TimerSettings
from jarvis.shared.events import ToolStatus

BRUSSELS = ZoneInfo("Europe/Brussels")
EVENING = datetime(2026, 12, 8, 21, 0, tzinfo=UTC)  # Tuesday, 22:00 in Brussels
FAST = TimerSettings.model_construct(ring_interval_s=0.05, ring_timeout_s=10.0)


def context(**kw: Any) -> ToolContext:
    fields: dict[str, Any] = {"call_id": "c1", "conversation_id": "c", "profile_id": None}
    return ToolContext(**{**fields, "lang": "fr", **kw})


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class Running(Clock):
    """A clock that moves with real time from `now`: rings time out."""

    def __init__(self, now: datetime) -> None:
        super().__init__(now)
        self.started = time.monotonic()

    def __call__(self) -> datetime:
        return self.now + timedelta(seconds=time.monotonic() - self.started)


async def no_ring(timer: Timer) -> None:
    pass


class Alarms:
    """The plugin's tools on a fake clock, with timers that never ring in a test."""

    def __init__(self, now: datetime) -> None:
        self.clock = Clock(now)
        self.timers = Timers(
            no_ring,
            ring_interval_s=10,
            ring_timeout_s=300,
            clock=lambda: self.clock().timestamp(),
        )
        config = JarvisConfig(llm=LLMSettings(model="m"))
        self.tools = create(PluginServices(config=config, timers=self.timers, clock=self.clock))

    async def __call__(self, tool: str, lang: str = "fr", **arguments: Any) -> Any:
        return await self.tools[tool](arguments, context(lang=lang))

    def moments(self) -> list[datetime]:
        return [datetime.fromtimestamp(a.ends_at, BRUSSELS) for a in self.timers.every("alarm")]


@pytest.fixture
async def alarms() -> AsyncIterator[Alarms]:
    plugin = Alarms(EVENING)
    yield plugin
    await plugin.timers.close()


async def test_a_time_past_today_means_tomorrow(alarms: Alarms) -> None:
    outcome = await alarms("alarm.set", time="07:00")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Alarme réglée pour demain à 7 h."
    assert alarms.moments() == [datetime(2026, 12, 9, 7, 0, tzinfo=BRUSSELS)]


async def test_a_time_still_to_come_is_today(alarms: Alarms) -> None:
    outcome = await alarms("alarm.set", time="23:30")
    assert outcome.speech == "Alarme réglée pour aujourd'hui à 23 h 30."


async def test_today_at_a_time_past_is_tomorrow_and_says_so(alarms: Alarms) -> None:
    # The model may write "today" for "réveille-moi à 7 h" said at night.
    outcome = await alarms("alarm.set", time="07:00", day="today")
    assert outcome.speech == "Alarme réglée pour demain à 7 h."


async def test_a_date_in_the_week_is_said_as_its_weekday(alarms: Alarms) -> None:
    outcome = await alarms("alarm.set", time="08:00", date="2026-12-10")
    assert outcome.speech == "Alarme réglée pour jeudi à 8 h."
    outcome = await alarms("alarm.set", time="06:30", day="tomorrow")
    assert outcome.speech == "Alarme réglée pour demain à 6 h 30."


@pytest.mark.parametrize(
    ("date", "speech"),
    [("2026-12-07", "Cette date est passée : je ne peux pas y mettre d'alarme."),
     ("2026-12-20", "Je règle les alarmes pour les sept prochains jours seulement.")],
)  # fmt: skip
async def test_a_past_or_far_date_is_refused(alarms: Alarms, date: str, speech: str) -> None:
    outcome = await alarms("alarm.set", time="07:00", date=date)
    assert outcome.status is ToolStatus.FAILED and outcome.speech == speech
    assert alarms.moments() == []


@pytest.mark.parametrize(
    "arguments",
    [{}, {"time": "7h"}, {"time": "25:00"}, {"time": "07:61"}, {"time": "07:00", "day": "soon"}],
)
async def test_bad_alarm_arguments_are_refused(alarms: Alarms, arguments: dict[str, Any]) -> None:
    with pytest.raises((ValidationError, ValueError)):
        await alarms("alarm.set", **arguments)


async def test_moving_an_alarm_sets_the_new_one_and_cancels_the_old(alarms: Alarms) -> None:
    await alarms("alarm.set", time="07:00")
    await alarms("alarm.set", time="07:00", date="2026-12-10")
    outcome = await alarms("alarm.set", time="07:30", replaces="07:00")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Alarme déplacée : demain à 7 h 30."
    assert alarms.moments() == [  # Thursday's 7 h is another day's: kept
        datetime(2026, 12, 9, 7, 30, tzinfo=BRUSSELS),
        datetime(2026, 12, 10, 7, 0, tzinfo=BRUSSELS),
    ]
    alone = await alarms("alarm.set", time="09:00", day="tomorrow", replaces="06:00")
    assert alone.speech == "Alarme réglée pour demain à 9 h. Je ne trouve pas cette alarme."


async def test_moving_an_alarm_never_guesses_which_old_one(alarms: Alarms) -> None:
    await alarms("alarm.set", time="07:00", date="2026-12-10")
    await alarms("alarm.set", time="07:00", date="2026-12-11")
    outcome = await alarms("alarm.set", time="07:30", replaces="07:00")
    assert outcome.status is ToolStatus.DONE and "not cancelled: 2" in outcome.summary
    assert outcome.speech == (
        "Alarme réglée pour demain à 7 h 30. Vous avez des alarmes jeudi à 7 h et vendredi "
        "à 7 h. Laquelle dois-je annuler ?"
    )
    assert len(alarms.moments()) == 3


async def test_a_day_and_a_date_together_are_refused(alarms: Alarms) -> None:
    with pytest.raises(ValidationError):
        await alarms("alarm.set", time="07:00", day="tomorrow", date="2026-12-10")


async def test_the_same_alarm_twice_is_one(alarms: Alarms) -> None:
    await alarms("alarm.set", time="07:00")
    outcome = await alarms("alarm.set", time="07:00", day="tomorrow")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Une alarme est déjà réglée pour demain à 7 h."
    assert len(alarms.moments()) == 1


async def test_listing_alarms_gives_their_moment_and_how_to_say_it(alarms: Alarms) -> None:
    await alarms("alarm.set", time="07:00")
    await alarms("alarm.set", time="23:00")
    await alarms("timer.start", label="pâtes", minutes=10)
    outcome = await alarms("alarm.list", day="all")
    assert outcome.speech is None  # the model phrases it, or the fast path's template
    assert [a["when"] for a in outcome.data["alarms"]] == [
        "aujourd'hui à 23 h",
        "demain à 7 h",
    ]
    assert outcome.data["alarms"][1]["date"] == "2026-12-09"
    tomorrow = await alarms("alarm.list", day="tomorrow")
    assert [a["when"] for a in tomorrow.data["alarms"]] == ["demain à 7 h"]
    timers = await alarms("timer.list", label="all")
    assert [t["label"] for t in timers.data["timers"]] == ["pâtes"]  # no alarm among them


async def test_cancelling_the_only_alarm(alarms: Alarms) -> None:
    none = await alarms("alarm.cancel", time="any")
    assert none.status is ToolStatus.FAILED and none.speech == "Aucune alarme n'est réglée."
    await alarms("alarm.set", time="07:00")
    outcome = await alarms("alarm.cancel", time="any")
    assert outcome.status is ToolStatus.DONE and outcome.speech == "Alarme annulée : demain à 7 h."
    assert alarms.moments() == []


async def test_cancelling_by_day_or_time_and_asking_between_several(alarms: Alarms) -> None:
    await alarms("alarm.set", time="07:00")
    await alarms("alarm.set", time="08:00", date="2026-12-10")
    outcome = await alarms("alarm.cancel", time="any")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == (
        "Vous avez des alarmes demain à 7 h et jeudi à 8 h. Laquelle dois-je annuler ?"
    )
    assert len(alarms.moments()) == 2  # nothing guessed
    missing = await alarms("alarm.cancel", time="09:00")
    assert (
        missing.status is ToolStatus.FAILED and missing.speech == "Je ne trouve pas cette alarme."
    )
    outcome = await alarms("alarm.cancel", time="any", day="tomorrow")
    assert outcome.speech == "Alarme annulée : demain à 7 h."
    outcome = await alarms("alarm.cancel", time="08:00")
    assert outcome.speech == "Alarme annulée : jeudi à 8 h."


async def test_an_alarm_a_week_ahead_is_next_weekday(alarms: Alarms) -> None:
    outcome = await alarms("alarm.set", time="08:00", date="2026-12-15")  # Tuesday again
    assert outcome.speech == "Alarme réglée pour mardi prochain à 8 h."


async def test_cancelling_while_one_rings_cancels_that_one(alarms: Alarms) -> None:
    alarms.clock.now = datetime(2026, 12, 8, 21, 59, 59, tzinfo=UTC)
    await alarms("alarm.set", time="23:00")  # rings in a second
    await alarms("alarm.set", time="07:00")  # tomorrow
    ringing = alarms.timers.every("alarm")[0]
    alarms.timers._ringing[ringing.key] = ringing  # as `Timers._run` does when it rings
    outcome = await alarms("alarm.cancel", time="any")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Alarme annulée : aujourd'hui à 23 h."
    assert alarms.timers.ringing("alarm") == []
    assert alarms.moments() == [datetime(2026, 12, 9, 7, 0, tzinfo=BRUSSELS)]


async def test_a_bad_time_to_cancel_is_refused(alarms: Alarms) -> None:
    with pytest.raises((ValidationError, ValueError)):
        await alarms("alarm.cancel", time="25:00")


async def test_english_alarms_use_a_12_hour_clock(alarms: Alarms) -> None:
    outcome = await alarms("alarm.set", lang="en", time="18:30", day="tomorrow")
    assert outcome.speech == "Alarm set for tomorrow at 6:30 PM."
    assert spoken_clock(7, 0, "en") == "7 AM" and spoken_clock(0, 15, "en") == "12:15 AM"


# Summer time: the alarm keeps its local time, on the calendar.


def test_an_alarm_across_the_spring_change_keeps_its_local_time() -> None:
    saturday_night = datetime(2027, 3, 27, 21, 0, tzinfo=UTC)  # 22:00 CET
    moment = alarm_moment(saturday_night, BRUSSELS, 7, 0)
    assert moment == datetime(2027, 3, 28, 7, 0, tzinfo=BRUSSELS)
    assert moment.astimezone(UTC).hour == 5  # CEST: one hour less than the night before


def test_an_alarm_across_the_autumn_change_keeps_its_local_time() -> None:
    saturday_night = datetime(2027, 10, 30, 21, 0, tzinfo=UTC)  # 23:00 CEST
    moment = alarm_moment(saturday_night, BRUSSELS, 7, 0)
    assert moment.astimezone(UTC) == datetime(2027, 10, 31, 6, 0, tzinfo=UTC)  # CET


def test_a_time_the_clocks_repeat_rings_the_first_time() -> None:
    saturday_night = datetime(2027, 10, 30, 21, 0, tzinfo=UTC)
    moment = alarm_moment(saturday_night, BRUSSELS, 2, 30)
    assert moment.astimezone(UTC) == datetime(2027, 10, 31, 0, 30, tzinfo=UTC)  # CEST


def test_a_time_the_clocks_skip_rings_just_after_the_jump() -> None:
    saturday_night = datetime(2027, 3, 27, 21, 0, tzinfo=UTC)
    moment = alarm_moment(saturday_night, BRUSSELS, 2, 30)
    assert (moment.hour, moment.minute) == (3, 30)


def test_an_explicit_past_date_is_refused() -> None:
    with pytest.raises(AlarmError) as refused:
        alarm_moment(EVENING, BRUSSELS, 7, 0, on=EVENING.date() - timedelta(days=1))
    assert refused.value.reason == "past"


# After a restart: late within 10 minutes, else reported (section 7: never replayed blindly).


class Published:
    def __init__(self) -> None:
        self.events: list[PluginEvent] = []

    async def __call__(self, event: PluginEvent) -> None:
        self.events.append(event)


async def until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)


async def own(
    folder: Path, clock: Clock, published: Published
) -> tuple[dict[str, Any], PluginServices]:
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST)
    services = PluginServices(config=config, publish=published, data_dir=folder, clock=clock)
    tools = dict(create(services))
    for start in services.on_start:
        await start()
    return tools, services


async def stopped(services: PluginServices) -> None:
    for stop in services.on_stop:
        await stop()


@pytest.mark.parametrize(
    ("down_for", "kind", "speech"),
    [(timedelta(minutes=5), "ring",
      "Votre alarme de 7 h devait sonner pendant que j'étais indisponible."),
     (timedelta(minutes=20), "message",
      "Votre alarme de 7 h n'a pas sonné : j'étais indisponible, il y a plus de dix minutes.")],
)  # fmt: skip
async def test_after_a_restart_an_alarm_rings_late_or_is_reported(
    tmp_path: Path, down_for: timedelta, kind: str, speech: str
) -> None:
    clock = Clock(EVENING)
    tools, services = await own(tmp_path, clock, Published())
    await tools["alarm.set"]({"time": "07:00"}, context())
    await stopped(services)  # Jarvis is down overnight
    clock.now = datetime(2026, 12, 9, 6, 0, tzinfo=UTC) + down_for  # 7:00 Brussels + …
    published = Published()
    tools, services = await own(tmp_path, clock, published)
    try:
        await until(lambda: bool(published.events))
        event = published.events[0]
        assert (event.kind, event.speech()) == (kind, speech)
        listed = await tools["alarm.list"]({"day": "all"}, context())
        assert listed.data["alarms"] == []
    finally:
        await stopped(services)


async def test_an_alarm_rings_on_the_device_that_set_it_until_stop(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 8, 21, 59, 59, 900_000, tzinfo=UTC))  # 22:59:59.9
    published = Published()
    tools, services = await own(tmp_path, clock, published)
    try:
        bedroom = context(profile_id="p_parent", device_id="bedroom")
        await tools["alarm.set"]({"time": "23:00"}, bedroom)  # due in 0.1 s
        await until(lambda: len(published.events) >= 2)  # it rings again, every 50 ms
        ring = published.events[0]
        assert (ring.kind, ring.device_id, ring.profile_id) == ("ring", "bedroom", "p_parent")
        assert ring.speech() == "C'est l'heure de votre alarme de 23 h."
        stop = await tools["timer.stop"]({"ring_ids": [ring.ring_id]}, context())
        assert stop.speech == "Alarme arrêtée."
        count = len(published.events)
        await asyncio.sleep(0.15)
        assert len(published.events) == count
    finally:
        await stopped(services)


async def test_an_alarm_nobody_stops_goes_quiet_and_is_told_later(tmp_path: Path) -> None:
    # Ben, after M2-06: it stops after the ring timeout, then Jarvis tells the person.
    clock = Running(datetime(2026, 12, 8, 21, 59, 59, 500_000, tzinfo=UTC))
    published = Published()
    config = JarvisConfig(
        llm=LLMSettings(model="m"),
        timers=TimerSettings.model_construct(ring_interval_s=0.05, ring_timeout_s=0.1),
    )
    services = PluginServices(config=config, publish=published, data_dir=tmp_path, clock=clock)
    tools = dict(create(services))
    for start in services.on_start:
        await start()
    try:
        clock.started = time.monotonic()  # set-up time does not count: due in 0.5 s
        await tools["alarm.set"]({"time": "23:00"}, context(device_id="bedroom"))
        await until(lambda: any(e.kind == "message" for e in published.events))
        told = [e for e in published.events if e.kind == "message"]
        assert [e.speech() for e in told] == ["Votre alarme de 23 h a sonné sans réponse."]
        assert told[0].device_id == "bedroom"
        listed = await tools["alarm.list"]({"day": "all"}, context())
        assert listed.data == {"alarms": [], "ringing": 0}
    finally:
        await stopped(services)


async def until_quiet(tools: dict[str, Any], timeout_s: float = 5.0) -> None:
    """Wait until nothing runs or rings any more: the timer rang to its timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        listed = await tools["timer.list"]({"label": "all"}, context())
        if not listed.data["timers"] and not listed.data["ringing"]:
            return
        await asyncio.sleep(0.01)


async def test_a_timer_nobody_stops_is_not_told_again(tmp_path: Path) -> None:
    clock = Running(EVENING)
    published = Published()
    config = JarvisConfig(
        llm=LLMSettings(model="m"),
        timers=TimerSettings.model_construct(ring_interval_s=0.05, ring_timeout_s=0.1),
    )
    services = PluginServices(config=config, publish=published, data_dir=tmp_path, clock=clock)
    tools = dict(create(services))
    for start in services.on_start:
        await start()
    try:
        await tools["timer.start"]({"label": "pâtes", "minutes": 0.001}, context())
        await until(lambda: any(e.kind == "ring" for e in published.events))
        await until_quiet(tools)
        await asyncio.sleep(0.05)  # a report would follow at once
        assert {e.kind for e in published.events} == {"ring"}
    finally:
        await stopped(services)


# Data rights (M2-03, M2-06): alarms keep their owner; erasure covers the person's own,
# and those without an owner stay the household's (M3-06).


async def test_erasure_keeps_another_person_s_alarms_in_the_file(tmp_path: Path) -> None:
    clock = Clock(EVENING)
    tools, services = await own(tmp_path, clock, Published())
    await tools["alarm.set"]({"time": "07:00"}, context(profile_id="p_parent"))
    await tools["alarm.set"]({"time": "06:00"}, context(profile_id="p_child"))
    await tools["timer.erase"]({"profile_id": "p_parent"}, context())
    await stopped(services)
    tools, services = await own(tmp_path, clock, Published())
    try:
        listed = await tools["alarm.list"]({"day": "all"}, context())
        assert [a["when"] for a in listed.data["alarms"]] == ["demain à 6 h"]
    finally:
        await stopped(services)


async def test_export_and_erase_cover_a_person_s_alarms_and_timers(alarms: Alarms) -> None:
    await alarms.tools["alarm.set"]({"time": "07:00"}, context(profile_id="p_parent"))
    await alarms.tools["alarm.set"]({"time": "06:00"}, context(profile_id="p_child"))
    await alarms.tools["timer.start"]({"label": "pâtes", "minutes": 10}, context())
    exported = await alarms.tools["timer.export"]({"profile_id": "p_parent"}, context())
    kinds = sorted((entry["kind"], entry["label"]) for entry in exported.data["timers"])
    assert kinds == [("alarm", None), ("timer", "pâtes")]  # not the child's alarm
    await alarms.tools["timer.erase"]({"profile_id": "p_parent"}, context())
    assert alarms.moments() == [datetime(2026, 12, 9, 6, 0, tzinfo=BRUSSELS)]
    assert [timer.label for timer in alarms.timers.every()] == ["pâtes"]  # no owner: kept
