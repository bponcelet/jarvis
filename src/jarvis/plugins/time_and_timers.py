"""Time, timers and alarms (tickets P-05, M2-03, M2-06): local, nothing leaves the house.

Starting or cancelling a timer is confirmed from the locales, and only once it is done
(AGENTS rules 6 and 8): the model never announces a timer that does not exist. The time
and the list of timers go back to the model, which phrases the answer.

Since M2-03 the timers run in this plugin's own process (ADR 0018):
- They are kept in `timers.sqlite3` in its folder, and survive a crash.
- A ring is an event, which Jarvis plays.
- "Stop" calls the hidden `timer.stop` with the ring ids, through `policy`.

Alarms (M2-06) are timers of kind "alarm", set for a time of day: the same rings, "stop"
and file. They ring on the device that set them and belong to the person who did.
"""

from __future__ import annotations

import itertools
import logging
import sqlite3
import uuid
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator, model_validator

from jarvis.services.scheduler.alarms import (
    AlarmError,
    Day,
    alarm_moment,
    parse_clock,
    spoken_clock,
    spoken_when,
)
from jarvis.services.scheduler.timers import (
    Timer,
    Timers,
    TimerStore,
    is_unnamed,
    spoken_duration,
    timer_label,
    timer_message,
    timer_speech,
)
from jarvis.services.tool_hub.plugin import (
    Handler,
    PluginEvent,
    PluginServices,
    ToolContext,
    ToolOutcome,
)
from jarvis.shared.clock import local_time
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import spoken_list, t

log = logging.getLogger(__name__)

MAX_MINUTES = 24 * 60


class _Start(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    minutes: float = Field(gt=0, le=MAX_MINUTES)


class _Cancel(BaseModel):
    label: str = Field(min_length=1, max_length=40)


class _Stop(BaseModel):
    ring_ids: list[str] = Field(min_length=1, max_length=64)


class _Alarm(BaseModel):
    time: str = Field(pattern=r"^\d{1,2}:\d{2}$")
    day: Day | None = None
    on: date | None = Field(default=None, alias="date")  # not `date`: the type
    replaces: str | None = Field(default=None, pattern=r"^\d{1,2}:\d{2}$")

    @model_validator(mode="after")
    def _one_day(self) -> _Alarm:
        if self.day is not None and self.on is not None:
            raise ValueError("give `day` or `date`, not both")
        return self

    @field_validator("time", "replaces")
    @classmethod
    def _a_time_of_day(cls, value: str | None) -> str | None:
        if value is not None:
            parse_clock(value)
        return value


class _Which(BaseModel):
    time: str = Field(default="any", pattern=r"^(\d{1,2}:\d{2}|any)$")

    @field_validator("time")
    @classmethod
    def _a_time_of_day(cls, value: str) -> str:
        if value != "any":
            parse_clock(value)
        return value

    day: Day | None = None
    on: date | None = Field(default=None, alias="date")  # not `date`: the type


class _Listed(BaseModel):
    day: Literal["all", "today", "tomorrow"] = "all"


class _Person(BaseModel):
    profile_id: str = Field(min_length=1, max_length=64)


SPEECH_MAX = 480  # under the result envelope's 500 characters


def create(services: PluginServices) -> Mapping[str, Handler]:
    timers = services.timers or _own_timers(services)
    zone = ZoneInfo(services.config.household.timezone)

    async def time_now(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        data = local_time(services.clock(), zone)
        return ToolOutcome(ToolStatus.DONE, f"{data['weekday']} {data['local_time']}", data)

    async def timer_start(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Start.model_validate(arguments)
        seconds = max(1, round(args.minutes * 60))
        timer = timers.start(
            timer_label(args.label, context.lang),
            seconds,
            context.lang,
            profile_id=context.profile_id,
            device_id=context.device_id,
        )
        duration = spoken_duration(seconds, context.lang)
        speech = timer_speech("started", timer.label, context.lang, duration=duration)
        return ToolOutcome(ToolStatus.DONE, f"timer started for {seconds} s", speech=speech)

    async def timer_cancel(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Cancel.model_validate(arguments)
        label = timer_label(args.label, context.lang)
        timer = timers.cancel(label)
        every = timers.every()
        if timer is None and is_unnamed(label, context.lang) and len(every) == 1:
            # "Annule le minuteur" with one timer, named or not: that one (M2-04).
            timer = timers.cancel(every[0].label)
        if timer is None:
            speech = timer_speech("not_found", label, context.lang)
            return ToolOutcome(ToolStatus.FAILED, "no such timer", speech=speech)
        speech = timer_speech("stopped", timer.label, context.lang)
        return ToolOutcome(ToolStatus.DONE, "timer cancelled", speech=speech)

    async def timer_list(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        running = [
            {"label": timer.label, "remaining_s": round(remaining)}
            for timer, remaining in timers.active()
        ]
        ringing = [timer.label for timer in timers.ringing()]
        data = {"timers": running, "ringing": ringing}
        return ToolOutcome(ToolStatus.DONE, f"{len(running)} running, {len(ringing)} ringing", data)

    async def timer_stop(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """ "Stop": silence the timers and alarms ringing under these ring ids (ADR 0018)."""
        args = _Stop.model_validate(arguments)
        stopped = timers.stop_ringing(set(args.ring_ids))
        if not stopped:
            return ToolOutcome(ToolStatus.DONE, "nothing was ringing")
        said = (
            t("alarm.stopped", timer.lang)
            if timer.kind == "alarm"
            else timer_speech("stopped", timer.label, timer.lang)
            for timer in stopped
        )
        speech = fit_speech(dict.fromkeys(said))  # "Alarme arrêtée." once for two alarms
        data = {"stopped": [timer.id for timer in stopped]}
        return ToolOutcome(ToolStatus.DONE, f"{len(stopped)} stopped", data, speech=speech)

    async def timer_export(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """The person's data (spec, section 6): their timers and alarms, and those without
        an owner. Until voices are recognised (M3), none has one: all are part of it."""
        args = _Person.model_validate(arguments)
        data = {"timers": [_exported(timer) for timer in timers.owned_by(args.profile_id)]}
        return ToolOutcome(ToolStatus.DONE, f"{len(data['timers'])} timers", data)

    async def timer_erase(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """Erasure (spec, section 6): irreversible, so `policy` asks for a confirmation
        first. The same timers and alarms as `export`."""
        args = _Person.model_validate(arguments)
        erased = timers.clear(args.profile_id)
        return ToolOutcome(ToolStatus.DONE, f"{len(erased)} timers erased")

    def now() -> datetime:
        return services.clock().astimezone(zone)

    def moment(alarm: Timer) -> datetime:
        return datetime.fromtimestamp(alarm.ends_at, zone)

    async def alarm_set(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Alarm.model_validate(arguments)
        hour, minute = parse_clock(args.time)
        lang = context.lang
        try:
            at = alarm_moment(now(), zone, hour, minute, day=args.day, on=args.on)
        except AlarmError as exc:
            speech = t(f"alarm.{exc.reason}", lang)
            return ToolOutcome(ToolStatus.FAILED, f"alarm refused: {exc.reason}", speech=speech)
        alarm, new = timers.set_alarm(
            at.timestamp(), lang, profile_id=context.profile_id, device_id=context.device_id
        )
        when = spoken_when(at, now().date(), lang)
        if args.replaces is not None:
            # "Change mon réveil de 7 h à 7 h 30": one call, the new alarm set first, so
            # the family is never left without one (M2-06 review).
            old = [
                other
                for other in timers.every("alarm")
                if other.id != alarm.id
                and (moment(other).hour, moment(other).minute) == parse_clock(args.replaces)
            ]
            same_day = [other for other in old if moment(other).date() == at.date()]
            old = same_day or old
            local = at.isoformat(timespec="minutes")
            if len(old) == 1:
                timers.cancel_alarm(old[0])
                said = t("alarm.moved", lang, when=when)
                return ToolOutcome(
                    ToolStatus.DONE, f"alarm moved to {local}", {"at": local}, speech=said
                )
            # The new one is set; the old one is not guessed, and the person is told.
            today = now().date()
            choices = spoken_list([spoken_when(moment(a), today, lang) for a in old], lang)
            left = t("alarm.which", lang, choices=choices) if old else t("alarm.not_found", lang)
            said = f"{t('alarm.set', lang, when=when)} {left}"
            summary = f"alarm set for {local}; old alarm not cancelled: {len(old)} match"
            return ToolOutcome(ToolStatus.DONE, summary, {"at": local}, speech=said)
        if not new:
            return ToolOutcome(
                ToolStatus.DONE, "already set", speech=t("alarm.already", lang, when=when)
            )
        local = at.isoformat(timespec="minutes")
        return ToolOutcome(
            ToolStatus.DONE,
            f"alarm set for {local}",
            {"at": local},
            speech=t("alarm.set", lang, when=when),
        )

    async def alarm_list(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Listed.model_validate(arguments)
        today = now().date()
        wanted = {"today": today, "tomorrow": today + timedelta(days=1)}.get(args.day)
        set_ = [
            {  # what to say, and the date: the model reads "07:00" out as it is written
                "when": spoken_when(moment(alarm), today, context.lang),
                "date": moment(alarm).date().isoformat(),
            }
            for alarm, _ in timers.active("alarm")
            if wanted is None or moment(alarm).date() == wanted
        ]
        ringing = len(timers.ringing("alarm"))
        data = {"alarms": set_, "ringing": ringing}
        return ToolOutcome(ToolStatus.DONE, f"{len(set_)} set, {ringing} ringing", data)

    async def alarm_cancel(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Which.model_validate(arguments)
        lang = context.lang
        today = now().date()
        day = args.on or (
            today + timedelta(days=1)
            if args.day == "tomorrow"
            else today
            if args.day == "today"
            else None
        )
        clock = parse_clock(args.time) if args.time != "any" else None
        alarms = timers.every("alarm")
        if not alarms:
            return ToolOutcome(ToolStatus.FAILED, "no alarm", speech=t("alarm.none", lang))
        ringing = timers.ringing("alarm")
        if args.time == "any" and day is None and len(ringing) == 1:
            alarms = ringing  # "coupe l'alarme" while it rings: that one, not tomorrow's
        found = [
            alarm
            for alarm in alarms
            if (day is None or moment(alarm).date() == day)
            and (clock is None or (moment(alarm).hour, moment(alarm).minute) == clock)
        ]
        if not found:
            return ToolOutcome(
                ToolStatus.FAILED, "no such alarm", speech=t("alarm.not_found", lang)
            )
        if len(found) > 1:
            choices = spoken_list([spoken_when(moment(a), today, lang) for a in found], lang)
            said = t("alarm.which", lang, choices=choices)
            return ToolOutcome(ToolStatus.FAILED, "several alarms: none cancelled", speech=said)
        timers.cancel_alarm(found[0])
        said = t("alarm.cancelled", lang, when=spoken_when(moment(found[0]), today, lang))
        return ToolOutcome(ToolStatus.DONE, "alarm cancelled", speech=said)

    return {
        "time.now": time_now,
        "timer.start": timer_start,
        "timer.cancel": timer_cancel,
        "timer.list": timer_list,
        "timer.stop": timer_stop,
        "timer.export": timer_export,
        "timer.erase": timer_erase,
        "alarm.set": alarm_set,
        "alarm.list": alarm_list,
        "alarm.cancel": alarm_cancel,
    }


def _exported(timer: Timer) -> dict[str, Any]:
    ends_at = datetime.fromtimestamp(timer.ends_at, UTC).isoformat(timespec="seconds")
    label = timer.label if timer.kind == "timer" else None  # an alarm's label is its moment
    return {"kind": timer.kind, "label": label, "lang": timer.lang, "ends_at": ends_at}


def fit_speech(sentences: Iterable[str]) -> str:
    """The sentences that fit the envelope's speech: a stop that worked is never reported
    as failed for its length."""
    said = ""
    for sentence in sentences:
        longer = f"{said} {sentence}".strip()
        if len(longer) > SPEECH_MAX:
            break
        said = longer
    return said


def open_store(folder: Path, name: str = "timers.sqlite3") -> TimerStore:
    """The plugin's file (the reminders plugin's too). A damaged one is deleted, so that
    the timers still work; its timers are lost, and no copy of their labels is left
    behind."""
    path = folder / name
    try:
        store = TimerStore(path)
    except sqlite3.DatabaseError as exc:
        _damaged(path, exc)
        return TimerStore(path)
    try:
        store.all()
    except sqlite3.DatabaseError as exc:
        store.close()
        _damaged(path, exc)
        return TimerStore(path)
    return store


# Errors that pass: the file is busy or out of reach, not damaged. The plugin fails to
# start and is tried again at its restart, the file kept.
TRANSIENT = ("SQLITE_BUSY", "SQLITE_LOCKED", "SQLITE_CANTOPEN", "SQLITE_IOERR", "SQLITE_FULL")


def _damaged(path: Path, exc: sqlite3.DatabaseError) -> None:
    name = getattr(exc, "sqlite_errorname", "") or ""
    if name.startswith(TRANSIENT):
        raise exc
    for leftover in (
        path,
        path.with_name(path.name + "-journal"),
        path.with_name(path.name + "-wal"),
    ):
        leftover.unlink(missing_ok=True)
    log.warning("timers file damaged (%s): deleted, starting empty", type(exc).__name__)


def _own_timers(services: PluginServices) -> Timers:
    """The timers of this process: each ring is an event for Jarvis (M2-03)."""
    publish = services.publish
    if publish is None:
        raise ValueError("the time_and_timers plugin needs the timers service or events")
    rings = itertools.count(1)
    zone = ZoneInfo(services.config.household.timezone)

    def said(key: str, timer: Timer) -> tuple[str, dict[str, str]]:
        if timer.kind == "alarm":
            at = datetime.fromtimestamp(timer.ends_at, zone)
            return f"alarm.{key}", {"time": spoken_clock(at.hour, at.minute, timer.lang)}
        return timer_message(key, timer.label, timer.lang)

    # Unique to this process: a restarted plugin's rings are not taken for repeats Jarvis
    # already heard (review of M2-03).
    process = uuid.uuid4().hex[:8]

    async def ring(timer: Timer) -> None:
        done = "ring" if timer.kind == "alarm" else "done"
        message, values = said("late" if timer.late else done, timer)
        await publish(
            PluginEvent(
                event_id=f"{timer.id}_{process}_{next(rings)}",
                kind="ring",
                ring_id=timer.id,
                message=message,
                values=dict(values),
                lang=timer.lang,
                profile_id=timer.profile_id,
                device_id=timer.device_id,  # the device that set it rings (M2-06)
            )
        )

    async def unanswered(timer: Timer) -> None:
        """An alarm nobody stopped goes quiet after `ring_timeout_s`; Jarvis tells the person
        the next time it hears them (Ben, after M2-06). A timer's ring was enough."""
        if timer.kind == "alarm":
            await tell(timer, "unanswered")

    async def missed(timer: Timer) -> None:
        await tell(timer, "missed")

    async def tell(timer: Timer, key: str) -> None:
        """A message said after the person's next answer: not a ring."""
        message, values = said(key, timer)
        event_id = f"{timer.id}_{process}_{key}"
        await publish(
            PluginEvent(
                event_id=event_id,
                kind="message",
                message=message,
                values=dict(values),
                lang=timer.lang,
                profile_id=timer.profile_id,
                device_id=timer.device_id,
            )
        )

    store = open_store(services.data_dir) if services.data_dir else None
    settings = services.config.timers
    timers = Timers(
        ring,
        ring_interval_s=settings.ring_interval_s,
        ring_timeout_s=settings.ring_timeout_s,
        store=store,
        on_missed=missed,
        on_unanswered=unanswered,
        clock=lambda: services.clock().timestamp(),  # one clock for the tools and the rings
    )
    services.on_start.append(timers.restore)

    async def close() -> None:
        await timers.close()
        if store is not None:
            store.close()

    services.on_stop.append(close)
    return timers


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (M2-03)
    from jarvis.services.tool_hub.serve import main

    main("time_and_timers", create)
