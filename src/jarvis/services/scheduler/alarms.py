"""When an alarm rings, and how that moment is said (ticket M2-06).

An alarm is asked for as a time of day, and maybe a day: "réveille-moi à 7 h",
"mets une alarme demain à 6 h 30", or a date the model worked out ("jeudi"). The moment
is computed in the household's time zone, on the calendar, never by adding 24 hours: a
summer-time change moves nothing ("7 h" stays 7 h). It is stored in UTC.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from jarvis.shared.i18n import t

MAX_DAYS = 7  # further on, it is a reminder (M2-07), not a wake-up

Day = Literal["today", "tomorrow"]


class AlarmError(ValueError):
    """An alarm that cannot be set: `reason` is "past" or "too_far"."""

    def __init__(self, reason: Literal["past", "too_far"]) -> None:
        super().__init__(f"alarm refused: {reason}")
        self.reason = reason


def alarm_moment(
    now: datetime,
    zone: ZoneInfo,
    hour: int,
    minute: int,
    *,
    day: Day | None = None,
    on: date | None = None,
) -> datetime:
    """The local moment of an alarm at `hour`:`minute`.

    - No day: today, or tomorrow when the time has passed ("réveille-moi à 7 h" at 22:00).
    - `day` "today" with a time passed: tomorrow too; the confirmation says "demain".
    - A date (`on`) before today is refused ("past"); beyond `MAX_DAYS`, "too_far".
    """
    today = now.astimezone(zone).date()
    if on is not None and on < today:
        raise AlarmError("past")
    target = on or (today + timedelta(days=1) if day == "tomorrow" else today)
    moment = _local(target, hour, minute, zone)
    if moment <= now:
        if target > today:  # tomorrow at a time already gone: cannot happen
            raise AlarmError("past")
        target += timedelta(days=1)
        moment = _local(target, hour, minute, zone)
    if (target - today).days > MAX_DAYS:
        raise AlarmError("too_far")
    return moment


def _local(day: date, hour: int, minute: int, zone: ZoneInfo) -> datetime:
    """`hour`:`minute` on `day` in `zone`. A time the clocks skip (2:30 on the spring
    night) becomes the time just after the jump (3:30); one they go through twice is the
    first of the two."""
    naive = datetime.combine(day, time(hour, minute))
    return naive.replace(tzinfo=zone).astimezone(UTC).astimezone(zone)


def parse_clock(text: str) -> tuple[int, int]:
    """ "07:30" as (7, 30). Raises `ValueError` for anything else."""
    hours, _, minutes = text.strip().partition(":")
    hour, minute = int(hours), int(minutes or 0)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"not a time of day: {text!r}")
    return hour, minute


def spoken_clock(hour: int, minute: int, lang: str) -> str:
    """ "7 h", "6 h 30"; "7 AM", "6:30 PM" where clocks have 12 hours."""
    if t("fast.clock_hours", lang).strip() == "12":
        half = t("alarm.am" if hour < 12 else "alarm.pm", lang)
        hour = hour % 12 or 12
        if minute == 0:
            return t("alarm.clock_on_the_hour_12", lang, hour=hour, half=half)
        return t("alarm.clock_12", lang, hour=hour, minute=f"{minute:02d}", half=half)
    if minute == 0:
        return t("alarm.clock_on_the_hour", lang, hour=hour)
    return t("alarm.clock", lang, hour=hour, minute=f"{minute:02d}")


def spoken_since(moment: datetime, today: date, lang: str) -> str | None:
    """A local moment of the last six days: "8 h 30" (today), "hier à 22 h", "lundi à
    9 h" (M3-07). None for older days (a weekday would be ambiguous) and for later days;
    a later time of today is the caller's to refuse (it knows the time, not only the day)."""
    offset = (today - moment.date()).days
    clock = spoken_clock(moment.hour, moment.minute, lang)
    if offset == 0:
        return t("pause.when_today", lang, time=clock)
    if offset == 1:
        return t("pause.when_yesterday", lang, time=clock)
    if 2 <= offset <= 6:
        weekday = t("alarm.weekdays", lang).split("|")[moment.weekday()].strip()
        return t("pause.when_weekday", lang, day=weekday, time=clock)
    return None


def spoken_day(day: date, today: date, lang: str) -> str:
    """ "aujourd'hui", "demain", the weekday ("jeudi"), or "jeudi prochain" a week ahead."""
    offset = (day - today).days
    if offset == 0:
        return t("alarm.today", lang)
    if offset == 1:
        return t("alarm.tomorrow", lang)
    weekday = t("alarm.weekdays", lang).split("|")[day.weekday()].strip()
    return t("alarm.next_week", lang, day=weekday) if offset >= 7 else weekday


def spoken_when(moment: datetime, today: date, lang: str) -> str:
    """ "demain à 7 h", from a local moment."""
    day = spoken_day(moment.date(), today, lang)
    return t("alarm.when", lang, day=day, time=spoken_clock(moment.hour, moment.minute, lang))
