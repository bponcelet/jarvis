"""Jarvis's own initiatives pause on "stop everything" (ticket M3-07). None exists yet:
a fake rule stands for them; what the family asked for (rings) never passes here."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from jarvis.services.scheduler.initiatives import ASKED_FOR, Initiatives, pause_announcement
from jarvis.shared.events import Priority, ProactiveCandidate
from jarvis.shared.i18n import t


def candidate(rule: str = "fake.briefing") -> ProactiveCandidate:
    return ProactiveCandidate(
        lang="fr",
        rule=rule,
        recipient_profile_id=None,
        priority=Priority.USEFUL,
        content={},
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )


class Delivered:
    def __init__(self) -> None:
        self.rules: list[str] = []

    async def __call__(self, proposed: ProactiveCandidate) -> None:
        self.rules.append(proposed.rule)


async def test_an_initiative_is_dropped_during_the_pause() -> None:
    delivered = Delivered()
    initiatives = Initiatives(paused=lambda: True, deliver=delivered)
    assert not await initiatives.propose(candidate())
    assert delivered.rules == []


async def test_an_initiative_is_delivered_once_resumed() -> None:
    paused = [True]
    delivered = Delivered()
    initiatives = Initiatives(paused=lambda: paused[0], deliver=delivered)
    await initiatives.propose(candidate())
    paused[0] = False
    assert await initiatives.propose(candidate())
    assert delivered.rules == ["fake.briefing"]


async def test_what_the_family_asked_for_passes_during_the_pause() -> None:
    # Ben's decision: alarms and reminders the family set keep ringing.
    delivered = Delivered()
    initiatives = Initiatives(paused=lambda: True, deliver=delivered)
    for rule in sorted(ASKED_FOR):
        assert await initiatives.propose(candidate(rule))
    assert delivered.rules == sorted(ASKED_FOR) and {"timer", "alarm", "reminder"} <= ASKED_FOR


# --- What Jarvis says at start while paused (M3-07) -------------------------------------

BRUSSELS = ZoneInfo("Europe/Brussels")
NOW = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)  # 19:00 in Brussels, a Saturday


def test_a_pause_since_today_is_said_with_its_time_in_the_household_s_zone() -> None:
    said = pause_announcement("2026-12-26T07:30:00+00:00", now=NOW, zone=BRUSSELS, lang="fr")
    assert said == t("pause.startup", "fr", when="8 h 30")


def test_a_pause_of_a_previous_day_names_that_day() -> None:
    said = pause_announcement("2026-12-24T20:00:00+00:00", now=NOW, zone=BRUSSELS, lang="fr")
    assert said == t("pause.startup", "fr", when="jeudi à 21 h")


def test_a_pause_of_more_than_six_days_counts_them() -> None:
    said = pause_announcement("2026-12-10T08:00:00+00:00", now=NOW, zone=BRUSSELS, lang="fr")
    assert said == t("pause.startup_days", "fr", days=16)


def test_a_pause_without_a_zone_is_read_as_utc() -> None:
    said = pause_announcement("2026-12-26T07:30:00", now=NOW, zone=BRUSSELS, lang="fr")
    assert said == t("pause.startup", "fr", when="8 h 30")


def test_a_pause_whose_time_is_unknown_is_still_said() -> None:
    for since in (None, "not a time", "9999-12-31T23:59:59+00:00"):  # the last overflows
        said = pause_announcement(since, now=NOW, zone=BRUSSELS, lang="fr")
        assert said == t("pause.startup_unknown", "fr")


def test_it_is_said_in_english_too() -> None:
    said = pause_announcement("2026-12-25T21:30:00+00:00", now=NOW, zone=BRUSSELS, lang="en")
    assert said == t("pause.startup", "en", when="10:30 PM yesterday")


def test_a_pause_set_in_the_future_reads_as_unknown() -> None:
    """A clock set back: the pause holds, but no negative count of days is said."""
    for since in ("2026-12-26T19:00:00+00:00", "2026-12-28T08:00:00+00:00"):
        said = pause_announcement(since, now=NOW, zone=BRUSSELS, lang="fr")
        assert said == t("pause.startup_unknown", "fr")
