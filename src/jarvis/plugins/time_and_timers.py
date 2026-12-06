"""Time and timers (ticket P-05): local, nothing leaves the house.

Starting or cancelling a timer is confirmed from the locales, and only once it is done
(AGENTS rules 6 and 8): the model never announces a timer that does not exist. The time
and the list of timers go back to the model, which phrases the answer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from jarvis.services.scheduler.timers import timer_label, timer_speech
from jarvis.services.tool_hub.plugin import Handler, PluginServices, ToolContext, ToolOutcome
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

MAX_MINUTES = 24 * 60


class _Start(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    minutes: float = Field(gt=0, le=MAX_MINUTES)


class _Cancel(BaseModel):
    label: str = Field(min_length=1, max_length=40)


def create(services: PluginServices) -> Mapping[str, Handler]:
    timers = services.timers
    if timers is None:
        raise ValueError("the time_and_timers plugin needs the timers service")
    zone = ZoneInfo(services.config.household.timezone)

    async def time_now(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        now = services.clock().astimezone(zone)
        data = {
            "local_time": now.strftime("%Y-%m-%dT%H:%M"),
            "weekday": now.strftime("%A"),
            "timezone": zone.key,
        }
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

    return {
        "time.now": time_now,
        "timer.start": timer_start,
        "timer.cancel": timer_cancel,
        "timer.list": timer_list,
    }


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
