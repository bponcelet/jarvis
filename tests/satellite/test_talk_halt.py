""" "Jarvis, arrête tout" by voice (ticket M3-07 PR 3b): on the fast path, never the
model, obeyed when unsure, never waiting for the speaker; it cuts the speech and the
rings, halts, pauses Jarvis's own initiatives, and says so."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any

from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.plugin import PluginServices, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t
from tests.services.tool_hub.test_control import Keeper

from .test_talk import (
    FAST_RINGS,
    VOICE,
    FakeVoiceActivityDetector,
    Harness,
    event,
    said,
    say,
    timer_call,
)
from .test_talk_confirm import CAMILLE, confirming


def sentences(*keys: str) -> list[str]:
    """Each sentence of the messages, as each is synthesized on its own."""
    return [part for key in keys for part in re.split(r"(?<=[.!?])\s+", t(key, "fr"))]


HALTED = sentences("halt.done", "halt.paused")


def halting(keeper: Keeper) -> Any:
    """The plugins in this process, with Jarvis's own "stop everything" built in."""

    def load() -> ToolRegistry:
        config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST_RINGS)
        services = PluginServices(config=config, memory=FactStore(":memory:"))
        return ToolRegistry.load(services, in_process=True, policy=Policy(), pause=keeper)

    return load


def spoken(harness: Harness) -> list[str]:
    return [text for text, _ in harness.synthesizer.spoken]


async def test_arrete_tout_halts_pauses_and_says_so_without_the_model() -> None:
    keeper = Keeper()
    harness = Harness(heard="Jarvis, arrête tout.", tools=halting(keeper))
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    assert harness.llm.requests == [] and keeper.steps == ["hold", "pause"]
    assert spoken(harness) == HALTED  # sentence by sentence: the first one comes fast
    assert "(stop everything)" in harness.printed


async def test_it_stops_a_ringing_timer_without_saying_it_stopped() -> None:
    keeper = Keeper()
    harness = Harness(llm=timer_call(), heard="Mets un minuteur.", tools=halting(keeper))
    await harness.ask()
    await harness.play(350, sleep=0.005)  # the timer rings
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    await harness.play(60, sleep=0.01)
    rings = spoken(harness).count("Le minuteur est terminé.")
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert spoken(harness).count("Le minuteur est terminé.") == rings  # no more rings
    assert spoken(harness)[-len(HALTED) :] == HALTED and "Minuteur arrêté." not in spoken(harness)


async def test_it_is_obeyed_when_whisper_is_unsure() -> None:
    keeper = Keeper()
    harness = Harness(
        heard="Arrête tout.", tools=halting(keeper), confidence=0.3, min_confidence=0.6
    )
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    assert keeper.steps == ["hold", "pause"] and spoken(harness) == HALTED


async def test_a_pause_it_cannot_write_is_said() -> None:
    harness = Harness(heard="Arrête tout.", tools=halting(Keeper(failing=True)))
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    assert spoken(harness) == sentences("halt.done", "halt.not_saved")


async def test_without_the_control_tool_it_says_it_cannot() -> None:
    harness = Harness(heard="Arrête tout.", tools=True)  # no household pause given
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    assert spoken(harness) == [t("halt.unavailable", "fr")] and harness.llm.requests == []


async def test_it_is_in_the_turn_log_as_a_halt(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(heard="Arrête tout.", tools=halting(Keeper()), turn_log=turns)
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    (line,) = (tmp_path / "turns.jsonl").read_text(encoding="utf-8").splitlines()
    assert '"kind":"halt"' in line.replace(" ", "") and "control.halt" in line


async def test_the_calls_cut_since_the_key_was_pressed_are_reported() -> None:
    # The press (or the wake word) cut the current call before the words came: the
    # halt is told since when, on the registry's clock.
    seen: list[float | None] = []
    keeper = Keeper()
    load = halting(keeper)

    def spying() -> ToolRegistry:
        registry = load()
        original = registry.stop_everything

        async def stop_everything(**kwargs: Any) -> Any:
            seen.append(kwargs.get("cut_since"))
            return await original(**kwargs)

        registry.stop_everything = stop_everything  # type: ignore[method-assign]
        return registry

    before = time.monotonic()
    harness = Harness(heard="Arrête tout.", tools=spying)
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    (cut_since,) = seen
    assert cut_since is not None and before <= cut_since <= time.monotonic()


async def test_it_opens_no_follow_up_window() -> None:
    # "Arrête tout" means silence: the next sound is not taken for a question.
    harness = Harness(
        heard="Jarvis, arrête tout.",
        tools=halting(Keeper()),
        settings=VOICE,
        detector=FakeVoiceActivityDetector(),
    )
    await say(harness, tap=True)
    await harness.play(100, sleep=0.002)
    await harness.quit()
    assert "(stop everything)" in harness.printed and "follow-up" not in harness.printed


async def test_a_yes_awaited_is_dropped_and_a_late_one_is_not_the_model_s() -> None:
    # The halt denied the call waiting for its yes: a yes after it runs nothing, and the
    # model never hears it (it could answer "c'est fait", AGENTS rule 8).
    harness, cleared = await confirming(CAMILLE, CAMILLE, CAMILLE, answers=("Arrête tout.", "Oui."))
    assert cleared == [] and len(harness.llm.requests) == 1
    assert said(harness).endswith(t("confirm.not_done", "fr"))


async def test_a_ring_it_cannot_stop_is_said_after_the_halt_in_the_speaker_s_language() -> None:
    harness = Harness(tools=halting(Keeper()))
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)

    async def plugin_down(*args: Any, **kwargs: Any) -> ToolOutcome:
        return ToolOutcome(ToolStatus.FAILED, "the plugin is not running")

    harness.registry.stop = plugin_down  # type: ignore[method-assign]
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    await harness.play(60, sleep=0.01)
    await harness.quit()
    said_after = harness.synthesizer.spoken[-(len(HALTED) + 1) :]
    assert said_after == [*((text, "fr") for text in HALTED), (t("tool.failed", "fr"), "fr")]
