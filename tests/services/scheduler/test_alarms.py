"""Moments said aloud (scheduler.alarms): "since when" for a past moment (M3-07)."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from jarvis.services.scheduler.alarms import spoken_since

TODAY = date(2026, 12, 26)  # a Saturday


@pytest.mark.parametrize(
    ("moment", "lang", "said"),
    [
        (datetime(2026, 12, 26, 14, 0), "fr", "aujourd'hui à 14 h"),
        (datetime(2026, 12, 25, 22, 30), "fr", "hier à 22 h 30"),
        (datetime(2026, 12, 21, 9, 0), "fr", "lundi à 9 h"),
        (datetime(2026, 12, 20, 9, 0), "fr", "dimanche à 9 h"),  # six days ago
        (datetime(2026, 12, 26, 14, 0), "en", "2 PM today"),
        (datetime(2026, 12, 25, 22, 30), "en", "10:30 PM yesterday"),
        (datetime(2026, 12, 21, 9, 0), "en", "Monday at 9 AM"),
    ],
)
def test_a_past_moment_of_the_last_days_is_said_by_its_day(
    moment: datetime, lang: str, said: str
) -> None:
    assert spoken_since(moment, TODAY, lang) == said


@pytest.mark.parametrize(
    "moment",
    [
        datetime(2026, 12, 19, 9, 0),  # a week ago: "samedi" would be today's weekday
        datetime(2026, 12, 27, 9, 0),  # tomorrow: a clock set back, not a past moment
    ],
)
def test_older_or_future_moments_have_no_day_to_say(moment: datetime) -> None:
    assert spoken_since(moment, TODAY, "fr") is None
