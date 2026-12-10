"""The household's local date and time, as data for the model (P-05, M1-12).

One shape for the `time.now` tool and for the clock block sent with every question, so
that the model reads the same fields in both.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def local_time(now: datetime, zone: ZoneInfo) -> dict[str, str]:
    """`now` (aware) in the household's time zone: minute, weekday and zone.

    The weekday is in English whatever the process locale (`%A` follows it).
    """
    local = now.astimezone(zone)
    return {
        "local_time": local.strftime("%Y-%m-%dT%H:%M"),
        "weekday": _WEEKDAYS[local.weekday()],
        "timezone": zone.key,
    }
