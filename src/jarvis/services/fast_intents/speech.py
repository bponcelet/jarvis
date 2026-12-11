"""What the fast path says for the time, the timers left (M2-04), a list (M2-05) and the
alarms (M2-06).

`timer.start`, `timer.cancel`, `list.add`, `alarm.set` and `alarm.cancel` confirm
themselves. `time.now`, `timer.list`, `list.read` and `alarm.list` return data, which the
model would turn into a sentence: here, locale templates do (`fast.*`, `list.*`,
`alarm.*`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from jarvis.services.scheduler.timers import (
    is_unnamed,
    spoken_duration,
    timer_key,
    timer_label,
    timer_message,
    timer_speech,
)
from jarvis.shared.i18n import spoken_list, t

MAX_TIMERS_SAID = 5
ROUND_FROM_S = 120  # from two minutes on, the time left is said to the minute
MAX_SAID = 10  # items of a list read aloud; `list.items_more` counts the rest

Render = Callable[[Mapping[str, Any], Mapping[str, Any], str], str | None]


def time_speech(data: Mapping[str, Any], arguments: Mapping[str, Any], lang: str) -> str | None:
    """ "Il est 8 h 05." from `time.now`'s data (local_time "2026-12-08T08:05")."""
    local = str(data.get("local_time", ""))
    try:
        hour, minute = int(local[11:13]), int(local[14:16])
    except ValueError:
        return None
    if t("fast.clock_hours", lang).strip() == "12":
        hour = hour % 12 or 12
    if minute == 0:
        return t("fast.time_on_the_hour", lang, hour=hour)
    return t("fast.time", lang, hour=hour, minute=f"{minute:02d}")


def timers_speech(data: Mapping[str, Any], arguments: Mapping[str, Any], lang: str) -> str | None:
    """The time left on each timer, from `timer.list`'s data; only the one asked about
    when the request named it."""
    asked = str(arguments.get("label", "all"))
    running = [(str(entry["label"]), int(entry["remaining_s"])) for entry in data.get("timers", [])]
    ringing = [str(label) for label in data.get("ringing", [])]
    if asked != "all" and not is_unnamed(asked, lang):
        wanted = timer_key(timer_label(asked, lang))
        running = [(label, left) for label, left in running if timer_key(label) == wanted]
        ringing = [label for label in ringing if timer_key(label) == wanted]
        if not running and not ringing:
            return timer_speech("not_found", asked, lang)
    if not running and not ringing:
        return t("fast.no_timer", lang)
    said = [_said("ringing", label, lang) for label in ringing]
    for label, left in running:
        if left >= ROUND_FROM_S:
            left = round(left / 60) * 60
        said.append(_said("left", label, lang, duration=spoken_duration(max(1, left), lang)))
    return " ".join(said[:MAX_TIMERS_SAID])


def _said(key: str, label: str, lang: str, **values: str) -> str:
    message, named = timer_message(f"timer_{key}", label, lang, prefix="fast")
    return t(message, lang, **named, **values)


def list_speech(data: Mapping[str, Any], arguments: Mapping[str, Any], lang: str) -> str | None:
    """ "Sur la liste courses : lait, pain et œufs." from `list.read`'s data. None for a
    list the household does not have ("la liste des best-sellers"): the model answers."""
    name = str(data.get("list", ""))
    items = [str(item) for item in data.get("items", [])]
    if not data.get("exists"):
        return None
    if not items:
        return t("list.empty", lang, list=name)
    if len(items) > MAX_SAID:
        said = ", ".join(items[:MAX_SAID])
        return t("list.items_more", lang, list=name, items=said, count=len(items) - MAX_SAID)
    return t("list.items", lang, list=name, items=spoken_list(items, lang))


def alarms_speech(data: Mapping[str, Any], arguments: Mapping[str, Any], lang: str) -> str | None:
    """ "Vous avez une alarme demain à 7 h." from `alarm.list`'s data."""
    said = [t("alarm.ringing", lang)] if data.get("ringing") else []
    whens = [str(alarm["when"]) for alarm in data.get("alarms", [])]
    if len(whens) == 1:
        said.append(t("alarm.one", lang, when=whens[0]))
    elif whens:
        said.append(t("alarm.some", lang, count=len(whens), whens=spoken_list(whens, lang)))
    return " ".join(said) or t("alarm.none", lang)


RENDERERS: dict[str, Render] = {
    "time.now": time_speech,
    "timer.list": timers_speech,
    "list.read": list_speech,
    "alarm.list": alarms_speech,
}
