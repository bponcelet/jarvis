"""The real model picks the right tools (ticket P-05). Not run in CI: needs Ollama.

`uv run pytest -m model tests/services/orchestrator/test_tools_model.py -s`
"""

from __future__ import annotations

import statistics
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from jarvis.backends.factory import make_llm
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn
from jarvis.services.scheduler.timers import Timer, Timers
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import load_config
from jarvis.shared.i18n import t

pytestmark = pytest.mark.model

CONFIG = Path(__file__).resolve().parents[3] / "config" / "dev-laptop.yaml"


async def no_ring(timer: Timer) -> None:
    pass


@pytest.fixture
async def timers() -> AsyncIterator[Timers]:
    clock = Timers(no_ring, ring_interval_s=10, ring_timeout_s=300)
    yield clock
    await clock.close()


async def ask(timers: Timers, question: str) -> tuple[str, float, Turn]:
    """What Jarvis says, and the milliseconds to the first piece of it."""
    config = load_config(CONFIG)
    registry = ToolRegistry.load(PluginServices(config=config, timers=timers))
    system = t("prompt.system", "fr", name="Jarvis")
    turn = Turn(make_llm(config), Conversation(system), registry=registry, conversation_id="c_1")
    started, first_ms, pieces = time.perf_counter(), 0.0, []
    async for piece in turn.reply(question, "fr"):
        first_ms = first_ms or (time.perf_counter() - started) * 1000
        pieces.append(piece)
    return "".join(pieces), first_ms, turn


@pytest.mark.parametrize(
    ("question", "label", "seconds"),
    [
        ("Mets un minuteur de 10 minutes pour les pâtes", "pâtes", 600),
        ("Minuteur de trois minutes pour les œufs", "œufs", 180),
        ("Lance un minuteur de trente secondes pour le thé", "thé", 30),
    ],
)
async def test_a_timer_request_starts_a_named_timer(
    timers: Timers, question: str, label: str, seconds: int
) -> None:
    said, first_ms, _ = await ask(timers, question)
    print(f"\n{question!r} -> {said!r} ({first_ms:.0f} ms)")
    ((timer, _),) = timers.active()
    assert label in timer.label.casefold() and timer.duration_s == seconds
    assert said.startswith("C'est parti pour")


async def test_the_time_comes_from_the_tool(timers: Timers) -> None:
    said, first_ms, _ = await ask(timers, "Quelle heure est-il ?")
    print(f"\n-> {said!r} ({first_ms:.0f} ms)")
    assert any(ch.isdigit() for ch in said)


async def test_cancel_and_list(timers: Timers) -> None:
    await ask(timers, "Mets un minuteur de 10 minutes pour les pâtes")
    said, _, _ = await ask(timers, "Il reste combien de temps sur les pâtes ?")
    print(f"\n-> {said!r}")
    assert any(ch.isdigit() for ch in said) or "minute" in said
    said, _, _ = await ask(timers, "Annule le minuteur des pâtes")
    print(f"-> {said!r}")
    assert timers.active() == [] and "arrêté" in said


async def test_chat_needs_no_tool(timers: Timers) -> None:
    said, _, _ = await ask(timers, "Raconte-moi une blague courte.")
    assert said and timers.active() == []


async def test_latency_to_the_first_words(timers: Timers) -> None:
    await ask(timers, "Bonjour.")  # warm up
    timer_ms, time_ms = [], []
    for _ in range(5):
        timer_ms.append((await ask(timers, "Mets un minuteur de 5 minutes pour le riz"))[1])
        time_ms.append((await ask(timers, "Quelle heure est-il ?"))[1])
    print(
        f"\nfirst words: timer median {statistics.median(timer_ms):.0f} ms "
        f"(max {max(timer_ms):.0f}), time median {statistics.median(time_ms):.0f} ms "
        f"(max {max(time_ms):.0f})"
    )


async def test_the_weather_comes_from_open_meteo(
    timers: Timers, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JARVIS__HOUSEHOLD__LATITUDE", "50.85")  # Brussels, for the test
    monkeypatch.setenv("JARVIS__HOUSEHOLD__LONGITUDE", "4.35")
    said, first_ms, _ = await ask(timers, "Quel temps fera-t-il demain ?")
    print(f"\n-> {said!r} ({first_ms:.0f} ms)")
    assert said.startswith("Je regarde.")
    assert any(ch.isdigit() for ch in said) and "adresse" not in said


async def test_web_search_goes_through_searxng(timers: Timers) -> None:
    said, first_ms, _ = await ask(timers, "Cherche sur le web la date de sortie de Python 3.14.")
    print(f"\n-> {said!r} ({first_ms:.0f} ms)")
    assert said.startswith("Je regarde.")
