"""Time and timers (tickets P-05, M2-03): local, nothing leaves the house.

Starting or cancelling a timer is confirmed from the locales, and only once it is done
(AGENTS rules 6 and 8): the model never announces a timer that does not exist. The time
and the list of timers go back to the model, which phrases the answer.

Since M2-03 the timers run in this plugin's own process (ADR 0018):
- They are kept in `timers.sqlite3` in its folder, and survive a crash.
- A ring is an event, which Jarvis plays.
- "Stop" calls the hidden `timer.stop` with the ring ids, through `policy`.
"""

from __future__ import annotations

import itertools
import logging
import sqlite3
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from jarvis.services.scheduler.timers import (
    Timer,
    Timers,
    TimerStore,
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
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

MAX_MINUTES = 24 * 60


class _Start(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    minutes: float = Field(gt=0, le=MAX_MINUTES)


class _Cancel(BaseModel):
    label: str = Field(min_length=1, max_length=40)


class _Stop(BaseModel):
    ring_ids: list[str] = Field(min_length=1, max_length=64)


def create(services: PluginServices) -> Mapping[str, Handler]:
    timers = services.timers or _own_timers(services)
    zone = ZoneInfo(services.config.household.timezone)

    async def time_now(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        data = local_time(services.clock(), zone)
        return ToolOutcome(ToolStatus.DONE, f"{data['weekday']} {data['local_time']}", data)

    async def timer_start(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Start.model_validate(arguments)
        seconds = max(1, round(args.minutes * 60))
        timer = timers.start(timer_label(args.label, context.lang), seconds, context.lang)
        duration = spoken_duration(seconds, context.lang)
        speech = timer_speech("started", timer.label, context.lang, duration=duration)
        return ToolOutcome(ToolStatus.DONE, f"timer started for {seconds} s", speech=speech)

    async def timer_cancel(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Cancel.model_validate(arguments)
        label = timer_label(args.label, context.lang)
        timer = timers.cancel(label)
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
        """ "Stop": silence the timers ringing under these ring ids (ADR 0018)."""
        args = _Stop.model_validate(arguments)
        stopped = timers.stop_ringing(set(args.ring_ids))
        if not stopped:
            return ToolOutcome(ToolStatus.DONE, "nothing was ringing")
        speech = " ".join(timer_speech("stopped", timer.label, timer.lang) for timer in stopped)
        data = {"stopped": [timer.id for timer in stopped]}
        return ToolOutcome(ToolStatus.DONE, f"{len(stopped)} stopped", data, speech=speech)

    return {
        "time.now": time_now,
        "timer.start": timer_start,
        "timer.cancel": timer_cancel,
        "timer.list": timer_list,
        "timer.stop": timer_stop,
    }


def _open_store(folder: Path) -> TimerStore:
    """The plugin's file; a damaged one is set aside, so that the timers still work."""
    path = folder / "timers.sqlite3"
    try:
        store = TimerStore(path)
        store.all()
        return store
    except sqlite3.DatabaseError as exc:
        aside = path.with_name(f"timers-damaged-{uuid.uuid4().hex[:8]}.sqlite3")
        path.replace(aside)
        log.warning("timers file damaged (%s): set aside, starting empty", type(exc).__name__)
        return TimerStore(path)


def _own_timers(services: PluginServices) -> Timers:
    """The timers of this process: each ring is an event for Jarvis (M2-03)."""
    publish = services.publish
    if publish is None:
        raise ValueError("the time_and_timers plugin needs the timers service or events")
    rings = itertools.count(1)
    # Unique to this process: a restarted plugin's rings are not taken for repeats Jarvis
    # already heard (review of M2-03).
    process = uuid.uuid4().hex[:8]

    async def ring(timer: Timer) -> None:
        message, values = timer_message("late" if timer.late else "done", timer.label, timer.lang)
        await publish(
            PluginEvent(
                event_id=f"{timer.id}_{process}_{next(rings)}",
                kind="ring",
                ring_id=timer.id,
                message=message,
                values=dict(values),
                lang=timer.lang,
            )
        )

    async def missed(timer: Timer) -> None:
        message, values = timer_message("missed", timer.label, timer.lang)
        event_id = f"{timer.id}_{process}_missed"
        await publish(
            PluginEvent(
                event_id=event_id,
                kind="message",
                message=message,
                values=dict(values),
                lang=timer.lang,
            )
        )

    store = _open_store(services.data_dir) if services.data_dir else None
    settings = services.config.timers
    timers = Timers(
        ring,
        ring_interval_s=settings.ring_interval_s,
        ring_timeout_s=settings.ring_timeout_s,
        store=store,
        on_missed=missed,
    )
    services.on_start.append(timers.restore)

    async def close() -> None:
        await timers.close()
        if store is not None:
            store.close()

    services.on_stop.append(close)
    return timers


def spoken_duration(seconds: int, lang: str) -> str:
    """ "une minute et 30 secondes": hours and minutes, or minutes and seconds."""
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        units = [(hours, "hour"), (minutes, "minute")]
    else:
        units = [(minutes, "minute"), (secs, "second")]
    parts = [
        t(f"duration.one_{unit}", lang) if count == 1 else t(f"duration.{unit}s", lang, n=count)
        for count, unit in units
        if count
    ]
    if len(parts) == 2:
        return t("duration.and", lang, first=parts[0], second=parts[1])
    return parts[0]


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (M2-03)
    from jarvis.services.tool_hub.serve import main

    main("time_and_timers", create)
