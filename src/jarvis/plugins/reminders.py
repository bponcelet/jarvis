"""Reminders (ticket M2-07): "rappelle-moi demain à 9 h d'appeler le garage".

A reminder is an alarm with a text. The text is the person's words: it is kept as data,
and Jarvis says it inside a locale sentence (`reminder.due`), never as an instruction to
the model.

- At its moment the reminder is said once. Without "merci", "c'est noté" or "stop", it
  is said once more after `timers.reminder_repeat_s`, then never again. Jarvis listens
  for a bare "merci" just after the reminder (the follow-up window), and with its name
  until the next turn or the second telling (`answerable_s`).
- A reminder asked for a precise time is said at that time, even in quiet hours (Ben,
  M2-07). One whose time Jarvis chose (`exact: false`: "ce soir", "plus tard") and that
  falls in quiet hours waits for their end.
- Like the timers (ADR 0018), reminders run in this plugin's own process, are kept in
  `reminders.sqlite3` and survive a crash. One due while Jarvis was down is said late
  within 10 minutes; beyond, it is said after the person's next answer, with its text:
  unlike a ring, its content still matters.
"""

from __future__ import annotations

import itertools
import re
import uuid
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator, model_validator

from jarvis.services.scheduler.alarms import (
    MAX_DAYS,
    AlarmError,
    Day,
    alarm_moment,
    parse_clock,
    spoken_when,
)
from jarvis.services.scheduler.quiet import after_quiet_hours
from jarvis.services.scheduler.timers import Timer, Timers, open_store
from jarvis.services.tool_hub.plugin import (
    Handler,
    PluginEvent,
    PluginServices,
    ToolContext,
    ToolOutcome,
    fit_speech,
)
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import spoken_list, t

KIND = "reminder"
TEXT_MAX = 200


class _Set(BaseModel):
    text: str = Field(min_length=1, max_length=TEXT_MAX)
    # Beyond seven days, refused in words (`reminder.too_far`), not by validation.
    minutes: float | None = Field(default=None, gt=0, le=366 * 24 * 60)
    time: str | None = Field(default=None, pattern=r"^\d{1,2}:\d{2}$")
    day: Day | None = None
    on: date | None = Field(default=None, alias="date")  # not `date`: the type
    exact: bool = True

    @field_validator("text")
    @classmethod
    def _one_line(cls, value: str) -> str:
        text = " ".join(value.split())
        if not text:
            raise ValueError("a reminder says something")
        return text

    @field_validator("time")
    @classmethod
    def _a_time_of_day(cls, value: str | None) -> str | None:
        if value is not None:
            parse_clock(value)
        return value

    @model_validator(mode="after")
    def _one_moment(self) -> _Set:
        if self.minutes is not None and self.time is not None:
            raise ValueError("give `minutes` or `time`")
        if self.minutes is None and self.time is None and self.day is None and self.on is None:
            raise ValueError("give `minutes` or `time`")  # a day alone: asked its time
        if self.minutes is not None and (self.day is not None or self.on is not None):
            raise ValueError("`day` and `date` go with `time`")
        if self.day is not None and self.on is not None:
            raise ValueError("give `day` or `date`, not both")
        return self


class _Which(BaseModel):
    about: str = Field(default="any", min_length=1, max_length=TEXT_MAX)


class _Listed(BaseModel):
    day: str = Field(default="all", pattern=r"^(all|today|tomorrow)$")


class _Stop(BaseModel):
    ring_ids: list[str] = Field(min_length=1, max_length=64)


class _Person(BaseModel):
    profile_id: str = Field(min_length=1)


def create(services: PluginServices) -> Mapping[str, Handler]:
    timers = services.timers or _own_reminders(services)
    household = services.config.household
    zone = ZoneInfo(household.timezone)

    def now() -> datetime:
        return services.clock().astimezone(zone)

    def moment(reminder: Timer) -> datetime:
        return datetime.fromtimestamp(reminder.ends_at, zone)

    def when(reminder: Timer, lang: str) -> str:
        return spoken_when(moment(reminder), now().date(), lang)

    async def reminder_set(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Set.model_validate(arguments)
        lang = context.lang
        if args.minutes is not None and args.minutes > MAX_DAYS * 24 * 60:
            said = t("reminder.too_far", lang)
            return ToolOutcome(ToolStatus.FAILED, "reminder refused: too_far", speech=said)
        if args.minutes is None and args.time is None:  # "le 5 janvier": at what time?
            reason = "what_time"
            if args.on is not None and args.on < now().date():
                reason = "past"
            elif args.on is not None and (args.on - now().date()).days > MAX_DAYS:
                reason = "too_far"
            said = t(f"reminder.{reason}", lang)
            return ToolOutcome(ToolStatus.FAILED, f"reminder refused: {reason}", speech=said)
        if args.minutes is not None:  # elapsed time, across a summer-time change too
            at = (services.clock().astimezone(UTC) + timedelta(minutes=args.minutes)).astimezone(
                zone
            )
        else:
            hour, minute = parse_clock(args.time or "")
            try:
                at = alarm_moment(now(), zone, hour, minute, day=args.day, on=args.on)
            except AlarmError as exc:
                said = t(f"reminder.{exc.reason}", lang)
                return ToolOutcome(
                    ToolStatus.FAILED, f"reminder refused: {exc.reason}", speech=said
                )
        # A time Jarvis chose waits for the end of quiet hours; one the person gave does not.
        moved = not args.exact and after_quiet_hours(at, household.quiet_hours) != at
        if moved:
            at = after_quiet_hours(at, household.quiet_hours)
            if (at.date() - now().date()).days > MAX_DAYS:  # moved past the seventh day
                said = t("reminder.too_far", lang)
                return ToolOutcome(ToolStatus.FAILED, "reminder refused: too_far", speech=said)
        _, new = timers.set_at(
            at.timestamp(),
            lang,
            KIND,
            args.text,
            profile_id=context.profile_id,
            device_id=context.device_id,
        )
        said = spoken_when(at, now().date(), lang)
        key = "reminder.already" if not new else "reminder.quiet" if moved else "reminder.set"
        local = at.isoformat(timespec="minutes")
        return ToolOutcome(
            ToolStatus.DONE,
            f"reminder for {local}" + (" (after quiet hours)" if moved else ""),
            {"at": local},
            speech=t(key, lang, when=said),
        )

    async def reminder_list(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Listed.model_validate(arguments)
        today = now().date()
        wanted = {"today": today, "tomorrow": today + timedelta(days=1)}.get(args.day)
        listed = [
            {"when": when(reminder, context.lang), "text": reminder.label}
            for reminder in timers.every(KIND)
            if wanted is None or moment(reminder).date() == wanted
        ]
        return ToolOutcome(ToolStatus.DONE, f"{len(listed)} reminders", {"reminders": listed})

    async def reminder_cancel(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Which.model_validate(arguments)
        lang = context.lang
        reminders = timers.every(KIND)
        if not reminders:
            return ToolOutcome(ToolStatus.FAILED, "no reminder", speech=t("reminder.none", lang))
        found = reminders if args.about == "any" else _about(reminders, args.about)
        if not found:
            said = t("reminder.not_found", lang)
            return ToolOutcome(ToolStatus.FAILED, "no such reminder", speech=said)
        if len(found) > 1:
            choices = spoken_list([when(r, lang) for r in found], lang)
            said = t("reminder.which", lang, choices=choices)
            return ToolOutcome(ToolStatus.FAILED, "several reminders: none cancelled", speech=said)
        timers.cancel_alarm(found[0])  # by its key, whatever its kind
        said = t("reminder.cancelled", lang, when=when(found[0], lang))
        return ToolOutcome(ToolStatus.DONE, "reminder cancelled", speech=said)

    async def reminder_stop(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """ "Merci", "c'est noté", "stop": the reminder was heard, no second telling."""
        args = _Stop.model_validate(arguments)
        stopped = timers.stop_ringing(set(args.ring_ids))
        if not stopped:
            return ToolOutcome(ToolStatus.DONE, "nothing was said")
        speech = fit_speech(dict.fromkeys(t("reminder.heard", r.lang) for r in stopped))
        return ToolOutcome(ToolStatus.DONE, f"{len(stopped)} heard", speech=speech)

    async def reminder_export(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """The person's reminders and those without an owner: all, until M3 (spec, 6)."""
        args = _Person.model_validate(arguments)
        data = {
            "reminders": [
                {
                    "text": reminder.label,
                    "lang": reminder.lang,
                    "at": datetime.fromtimestamp(reminder.ends_at, UTC).isoformat(),
                    "profile_id": reminder.profile_id,  # None: the household's
                }
                for reminder in timers.stored_for(args.profile_id)
                if reminder.kind == KIND
            ]
        }
        return ToolOutcome(ToolStatus.DONE, f"{len(data['reminders'])} reminders", data)

    async def reminder_erase(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """Irreversible: `policy` asks for a confirmation first. The same as `export`."""
        args = _Person.model_validate(arguments)
        erased = [r for r in timers.owned_by(args.profile_id) if r.kind == KIND]
        for reminder in erased:
            timers.cancel_alarm(reminder)
        return ToolOutcome(ToolStatus.DONE, f"{len(erased)} reminders erased")

    return {
        "reminder.set": reminder_set,
        "reminder.list": reminder_list,
        "reminder.cancel": reminder_cancel,
        "reminder.stop": reminder_stop,
        "reminder.export": reminder_export,
        "reminder.erase": reminder_erase,
    }


def _about(reminders: list[Timer], about: str) -> list[Timer]:
    """The reminders whose text holds every word of `about` ("garage"), as whole words:
    "art" is not in "partir"."""
    wanted = set(_words(about))
    return [r for r in reminders if wanted <= set(_words(r.label))]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _own_reminders(services: PluginServices) -> Timers:
    """The reminders of this process: each telling is an event for Jarvis (ADR 0018)."""
    publish = services.publish
    if publish is None:
        raise ValueError("the reminders plugin needs the timers service or events")
    settings = services.config.timers
    tellings = itertools.count(1)
    process = uuid.uuid4().hex[:8]  # a restarted plugin's events are new ones

    async def say(reminder: Timer) -> None:
        await publish(
            PluginEvent(
                event_id=f"{reminder.id}_{process}_{next(tellings)}",
                kind="ring",
                ring_id=reminder.id,
                message="reminder.late" if reminder.late else "reminder.due",
                values={"text": reminder.label},  # data: said inside the locale sentence
                lang=reminder.lang,
                profile_id=reminder.profile_id,
                device_id=reminder.device_id,
                # "Jarvis, merci" a while later still spares the second telling.
                answerable_s=settings.reminder_repeat_s,
            )
        )

    async def missed(reminder: Timer) -> None:
        await publish(
            PluginEvent(
                event_id=f"{reminder.id}_{process}_missed",
                kind="message",
                message="reminder.missed",
                values={"text": reminder.label},
                lang=reminder.lang,
                profile_id=reminder.profile_id,
                device_id=reminder.device_id,
            )
        )

    store = open_store(services.data_dir, "reminders.sqlite3") if services.data_dir else None
    # Said at its moment, then once more after `reminder_repeat_s`: two tellings. The
    # window ends between the second telling and a third.
    reminders = Timers(
        say,
        sleep=services.sleep,
        ring_interval_s=settings.reminder_repeat_s,
        ring_timeout_s=settings.reminder_repeat_s * 1.5,
        store=store,
        on_missed=missed,
        clock=lambda: services.clock().timestamp(),
    )
    services.on_start.append(reminders.restore)

    async def close() -> None:
        await reminders.close()
        if store is not None:
            store.close()

    services.on_stop.append(close)
    return reminders


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (ADR 0018)
    from jarvis.services.tool_hub.serve import main

    main("reminders", create)
