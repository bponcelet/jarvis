"""Jarvis's own initiatives pause on "stop everything" (ticket M3-07). None exists yet:
a fake rule stands for them; what the family asked for (rings) never passes here."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from jarvis.services.scheduler.initiatives import ASKED_FOR, Initiatives
from jarvis.shared.events import Priority, ProactiveCandidate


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
