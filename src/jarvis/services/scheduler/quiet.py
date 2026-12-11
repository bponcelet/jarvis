"""Quiet hours (ticket M2-07; technical spec, section 7): when Jarvis keeps quiet.

A reminder asked for a precise time is said at that time, even in quiet hours: the person
chose it (Ben, M2-07). One whose time Jarvis chose ("ce soir", "plus tard") and that
falls in quiet hours waits for their end.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta


def in_quiet_hours(moment: datetime, quiet: tuple[time, time]) -> bool:
    """Whether the local `moment` falls in `quiet` (start, end), which may span midnight."""
    start, end = quiet
    now = moment.time().replace(tzinfo=None)
    if start <= end:
        return start <= now < end
    return now >= start or now < end


def after_quiet_hours(moment: datetime, quiet: tuple[time, time]) -> datetime:
    """`moment`, or the end of the quiet hours it falls in (local, aware)."""
    if not in_quiet_hours(moment, quiet):
        return moment
    _, end = quiet
    day = (
        moment.date()
        if moment.time().replace(tzinfo=None) < end
        else moment.date() + timedelta(days=1)
    )
    naive = datetime.combine(day, end)
    return naive.replace(tzinfo=moment.tzinfo)
