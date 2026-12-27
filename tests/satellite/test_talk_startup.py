""" "Je suis en pause depuis…" (ticket M3-07 PR 3c): a pause kept across a restart is
said aloud at start, once, in the household's first language; a press cuts it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from jarvis.services.scheduler.initiatives import pause_announcement
from jarvis.shared.engines import AudioChunk
from jarvis.shared.i18n import t
from jarvis.shared.spoken import spoken_form

from .test_talk import Harness, RecordingSynthesizer

ZONE = "Europe/Brussels"


class Paused:
    """The household's pause, as `LivePause` reads it: "" when not paused, None when
    it cannot be read (which counts as paused)."""

    def __init__(self, since: str | None) -> None:
        self._since = since

    def paused(self) -> bool:
        return self._since != ""

    def since(self) -> str | None:
        return self._since or None


def spoken(harness: Harness) -> list[str]:
    return [text for text, _ in harness.synthesizer.spoken]


NOW = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)  # 19:00 in Brussels


def an_hour_ago() -> tuple[str, str]:
    """A pause an hour old, and what is said about it at NOW (as written)."""
    since = (NOW - timedelta(hours=1)).isoformat(timespec="seconds")
    return since, pause_announcement(since, now=NOW, zone=ZoneInfo(ZONE), lang="fr")


class EndlessPause(RecordingSynthesizer):
    """The pause's sentence never ends: only a press can free the voice for an answer."""

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        if "pause" not in text:
            async for chunk in super().synthesize(text, lang, voice):
                yield chunk
            return
        self.spoken.append((text, lang))
        async for chunk in super(RecordingSynthesizer, self).synthesize("Je", lang, voice):
            yield chunk
        await asyncio.Event().wait()


def aloud(text: str) -> str:
    """As it is synthesized: "8 heures 26" for "8 h 26"."""
    return spoken_form(text, "fr")


async def test_a_pause_is_said_at_start_before_anything_is_asked() -> None:
    since, said = an_hour_ago()
    harness = Harness(pause=Paused(since), timezone=ZONE, clock=lambda: NOW)
    await harness.play(100, sleep=0.002)
    await harness.quit()
    assert spoken(harness) == [aloud(said)] and f"jarvis: {said}" in harness.printed
    assert harness.llm.requests == []  # said, not asked


async def test_nothing_is_said_when_jarvis_is_not_paused() -> None:
    harness = Harness(pause=Paused(""), timezone=ZONE)
    await harness.play(100, sleep=0.002)
    await harness.quit()
    assert spoken(harness) == []


async def test_a_pause_that_cannot_be_read_is_said_as_such() -> None:
    harness = Harness(pause=Paused(None), timezone=ZONE)
    await harness.play(100, sleep=0.002)
    await harness.quit()
    assert spoken(harness) == [aloud(t("pause.startup_unknown", "fr"))]


async def test_a_press_cuts_it_and_the_question_is_answered() -> None:
    since, said = an_hour_ago()
    harness = Harness(
        pause=Paused(since), timezone=ZONE, clock=lambda: NOW, synthesizer=EndlessPause()
    )
    for _ in range(200):  # until it is being said
        await harness.play(1, sleep=0.002)
        if spoken(harness):
            break
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    assert spoken(harness) == [aloud(said), "Il est dix heures.", "Bonne journée."]  # once
