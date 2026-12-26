"""Jarvis's own initiatives, paused by "stop everything" (ticket M3-07; spec, section 9).

An initiative is a message Jarvis proposes by itself (a briefing, a suggestion: M4's
rules). While a parent has not resumed after "stop everything", none is delivered.
What the family asked for (a timer, an alarm, a reminder) is not an initiative: it keeps
ringing during the pause (Ben's decision).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from jarvis.shared.events import ProactiveCandidate

log = logging.getLogger(__name__)

# Rules that carry what the family asked for: never paused. Rings themselves are plugin
# events and never come here (ADR 0018); M4 must mark such candidates explicitly rather
# than by a name that an initiative could share (review of M3-07 PR 1).
ASKED_FOR = frozenset({"timer", "alarm", "reminder"})


class Initiatives:
    """The gate every proposed message goes through. `paused` is read at each proposal:
    a resume by another process (`jarvis resume`) applies to the next one."""

    def __init__(
        self,
        *,
        paused: Callable[[], bool],
        deliver: Callable[[ProactiveCandidate], Awaitable[None]],
    ) -> None:
        self._paused = paused
        self._deliver = deliver

    async def propose(self, candidate: ProactiveCandidate) -> bool:
        """Deliver `candidate` unless Jarvis is paused; returns whether it was."""
        if candidate.rule not in ASKED_FOR and self._paused():
            log.info("initiative dropped: paused", extra={"rule": candidate.rule})
            return False
        await self._deliver(candidate)
        return True
