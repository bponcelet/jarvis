""" "Stop" to a ring, cut by a press (ticket M3-07 PR 3d): the plugin is still told to
stop, and a ring that would not stop is never a silent failure."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

from .test_talk import Harness, event
from .test_talk_halt import spoken, until


async def ringing() -> Harness:
    harness = Harness(tools=True)
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)
    return harness


async def press(harness: Harness) -> None:
    harness.keys.press()
    await asyncio.sleep(0)
    harness.keys.release()
    await harness.play(10, sleep=0.005)


async def test_a_press_while_stop_waits_for_its_plugin_still_stops_the_ring() -> None:
    harness = await ringing()
    assert harness.registry is not None
    reached, released, finished = asyncio.Event(), asyncio.Event(), []

    async def slow(*args: Any, **kwargs: Any) -> ToolOutcome:
        reached.set()
        await released.wait()
        finished.append(args)
        return ToolOutcome(ToolStatus.DONE, "stopped")

    harness.registry.stop = slow  # type: ignore[method-assign]
    harness.transcriber.text = "Stop."
    await harness.ask()
    await until(harness, reached.is_set)
    await press(harness)  # "Jarvis…" while the plugin is slow to answer
    released.set()
    await harness.play(10, sleep=0.005)
    await harness.quit()
    assert len(finished) == 1  # told to stop, not cancelled with the turn


@pytest.mark.parametrize("ending", ["failed", "stopped"])
async def test_a_ring_not_stopped_after_a_press_is_told_after_the_next_answer(
    ending: str,
) -> None:
    # One that stopped is not told: "Minuteur arrêté" was for the moment.
    harness = await ringing()
    assert harness.registry is not None
    reached, released = asyncio.Event(), asyncio.Event()

    async def slow_and_failing(*args: Any, **kwargs: Any) -> ToolOutcome:
        reached.set()
        await released.wait()
        if ending == "stopped":
            return ToolOutcome(ToolStatus.DONE, "stopped", speech="Minuteur arrêté.")
        return ToolOutcome(ToolStatus.FAILED, "the plugin is not running")

    harness.registry.stop = slow_and_failing  # type: ignore[method-assign]
    harness.transcriber.text = "Stop."
    await harness.ask()
    await until(harness, reached.is_set)
    await press(harness)
    released.set()  # it fails, its turn gone
    await harness.play(10, sleep=0.005)
    harness.transcriber.text = "Quelle heure est-il ?"
    answers = harness.printed.count("first audio")
    await harness.ask()
    late = t("halt.ring_not_stopped", "fr")
    if ending == "stopped":
        await until(harness, lambda: harness.printed.count("first audio") > answers)
        await harness.play(50, sleep=0.005)
        await harness.quit()
        assert spoken(harness)[-1].startswith("Il est") and late not in spoken(harness)
        return
    await until(harness, lambda: late in spoken(harness))
    await harness.quit()
    *_, answer, note = spoken(harness)
    assert answer.startswith("Il est") and note == late
    assert spoken(harness).count(late) == 1
