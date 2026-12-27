""" "Jarvis, arrête tout" by voice (ticket M3-07 PR 3b): on the fast path, never the
model, obeyed when unsure, never waiting for the speaker; it cuts the speech and the
rings, halts, pauses Jarvis's own initiatives, and says so."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any

import pytest

from jarvis.backends.fake import FakeLLM, FakeSynthesizer
from jarvis.satellite import talk as talk_module
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.plugin import PluginServices, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t
from tests.services.tool_hub.test_control import Home, Keeper

from .test_talk import (
    FAST_RINGS,
    VOICE,
    FakeVoiceActivityDetector,
    Harness,
    event,
    logged,
    said,
    say,
    timer_call,
)
from .test_talk_confirm import CAMILLE, SHORT, confirming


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


def watched(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """When Jarvis starts and stops speaking, as the barge-in by voice sees it."""
    speaking: list[bool] = []

    class Watched(talk_module.WatchedPlayback):
        def __init__(self, playback: Any) -> None:
            super().__init__(playback)
            self.on_speaking = speaking.append

    monkeypatch.setattr(talk_module, "WatchedPlayback", Watched)
    return speaking


async def until(harness: Harness, done: Any, steps: int = 1000) -> None:
    """Play until `done()`, however slow the machine (CI)."""
    for _ in range(steps):
        if done():
            return
        await harness.play(1, sleep=0.005)
    raise AssertionError("never happened")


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


async def test_a_timer_set_before_still_rings_during_the_pause() -> None:
    # Ben's decision: what the family asked for keeps ringing; only Jarvis's own
    # initiatives wait for a parent.
    keeper = Keeper()
    harness = Harness(heard="Jarvis, arrête tout.", tools=halting(keeper))
    await harness.ask()
    await until(harness, lambda: spoken(harness)[-len(HALTED) :] == HALTED)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event(ring_id="timer_b"))
    ring = t("timer.done", "fr", name="pâtes")
    await until(harness, lambda: ring in spoken(harness))
    await harness.quit()
    assert keeper.steps == ["hold", "pause"]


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


async def test_without_the_control_tool_it_says_it_cannot(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(heard="Arrête tout.", tools=True, turn_log=turns)  # no household pause
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    assert spoken(harness) == [t("halt.unavailable", "fr")] and harness.llm.requests == []
    (line,) = logged(tmp_path / "turns.jsonl")
    assert line["kind"] == "halt" and line["fast_intent"] is None and line["tools"] == []


async def test_a_halt_it_cannot_say_is_logged_whole(tmp_path: Path) -> None:
    keeper = Keeper()
    harness = Harness(
        heard="Arrête tout.",
        tools=halting(keeper),
        synthesizer=FakeSynthesizer(available=False),
        turn_log=TurnLog(tmp_path / "turns.jsonl"),
    )
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    (line,) = logged(tmp_path / "turns.jsonl")
    assert keeper.steps == ["hold", "pause"] and not line["interrupted"]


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
    failed = t("tool.failed", "fr")
    await until(harness, lambda: failed in spoken(harness))  # the halt played, then this
    await harness.play(20, sleep=0.005)
    await harness.quit()
    said_after = harness.synthesizer.spoken[-(len(HALTED) + 1) :]
    assert said_after == [*((text, "fr") for text in HALTED), (t("tool.failed", "fr"), "fr")]


async def test_a_ring_plugin_that_hangs_neither_holds_nor_loses_the_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reviews of PR 3b: the rings' stop calls (up to 4 s) come after the halt and its
    # words; Jarvis is not speaking while it waits for them (the wake word is heard, no
    # voice barges in); a press meanwhile cuts the turn, which is still logged.
    speaking = watched(monkeypatch)
    keeper = Keeper()
    harness = Harness(tools=halting(keeper), turn_log=TurnLog(tmp_path / "turns.jsonl"))
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)
    stopping, released = asyncio.Event(), asyncio.Event()
    cut: list[bool] = []

    async def stuck(*args: Any, **kwargs: Any) -> ToolOutcome:
        stopping.set()
        try:
            await released.wait()
        except asyncio.CancelledError:
            cut.append(True)
            raise
        return ToolOutcome(ToolStatus.DONE, "stopped")

    harness.registry.stop = stuck  # type: ignore[method-assign]
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    for _ in range(300):
        await harness.play(1, sleep=0.005)
        if stopping.is_set():
            break
    assert stopping.is_set() and keeper.steps == ["hold", "pause"]  # halted first
    for _ in range(300):  # its words do not wait for the rings' stop either
        await harness.play(1, sleep=0.005)
        if spoken(harness)[-len(HALTED) :] == HALTED:
            break
    assert spoken(harness)[-len(HALTED) :] == HALTED and not released.is_set()
    for _ in range(1000):  # the last one played: then it waits for the rings
        await harness.play(1, sleep=0.005)
        if speaking[-1:] == [False]:
            break
    assert speaking[-1:] == [False] and not released.is_set()  # silent while it waits
    await harness.play(20, sleep=0.005)
    assert speaking[-1:] == [False]  # and stays so
    harness.keys.press()  # pressed again while it waits to say a failure: cuts the turn
    await asyncio.sleep(0)
    harness.keys.release()
    await harness.play(30, sleep=0.01)
    assert cut == []  # the rings' stop goes on: it is not the words
    await harness.quit()
    assert cut == [True]  # Jarvis stopping stops its plugins' calls too
    (line,) = [line for line in logged(tmp_path / "turns.jsonl") if line["kind"] == "halt"]
    assert not line["interrupted"]  # its words were heard: the press cut the silent wait
    assert line["fast_intent"] == "control.halt"
    assert [(call["name"], call["status"]) for call in line["tools"]] == [("control.halt", "done")]


async def test_it_never_waits_for_who_is_speaking(tmp_path: Path) -> None:
    keeper = Keeper()
    steps_when_cancelled: list[list[str]] = []

    async def never(audio: Any) -> Any:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:  # not needed: its work stops before the halt's
            steps_when_cancelled.append(list(keeper.steps))
            raise

    harness = Harness(
        heard="Arrête tout.",
        tools=halting(keeper),
        identify=never,
        turn_log=TurnLog(tmp_path / "turns.jsonl"),
    )
    await harness.ask()
    await harness.play(60)
    await harness.quit()
    assert spoken(harness) == HALTED and steps_when_cancelled == [[]]
    (line,) = logged(tmp_path / "turns.jsonl")
    assert line.get("speaker_wait_ms") is None and line.get("profile_id") is None


async def test_a_yes_awaited_after_who_is_speaking_is_dropped_too() -> None:
    # "Qui me parle ?" after a short yes: "arrête tout" drops the call it waits for.
    harness, cleared = await confirming(
        CAMILLE, SHORT, CAMILLE, CAMILLE, answers=("Oui.", "Arrête tout.", "Oui.")
    )
    assert t("speaker.who", "fr") in said(harness)  # the yes waited behind the question
    assert cleared == [] and len(harness.llm.requests) == 1
    assert said(harness).endswith(t("confirm.not_done", "fr"))


CUT = sentences("halt.done", "tool.interrupted", "halt.paused")


def filling(home: Home) -> Harness:
    """The model starts filling the list, which never ends (until it is cut)."""
    fill = ToolCallRequest(id="f1", name="pantry_fill", arguments={"list": "courses"})
    llm = FakeLLM("C'est fait.", tool_calls=[fill])
    return Harness(llm=llm, heard="Remplis la liste.", tools=lambda: home.tools)


async def started(harness: Harness, home: Home) -> None:
    await harness.ask()
    for _ in range(300):
        await harness.play(1, sleep=0.002)
        if home.started.is_set():
            return
    raise AssertionError("the call did not start")


async def test_a_call_the_press_cut_is_said_unknown() -> None:
    home = Home(Keeper())
    harness = filling(home)
    await started(harness, home)
    harness.transcriber.text = "Arrête tout."
    await harness.ask()  # the press cuts the call before the words come
    await harness.play(100)
    await harness.quit()
    assert spoken(harness)[-len(CUT) :] == CUT


async def test_a_call_cut_by_an_earlier_press_without_words_is_said_unknown_too() -> None:
    # Review of PR 3b: a press released at once (or the "Oui ?" the name alone opens)
    # cut the call; the press with the words, later, must not hide it.
    home = Home(Keeper())
    harness = filling(home)
    await started(harness, home)
    harness.keys.press()
    await asyncio.sleep(0)
    harness.keys.release()  # at once: abandoned, but the call is cut
    await harness.play(30, sleep=0.002)
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    await harness.play(100)
    await harness.quit()
    assert spoken(harness)[-len(CUT) :] == CUT


async def test_a_call_cut_before_the_last_request_heard_is_not_reported() -> None:
    # The request heard after the cut began a new utterance: a later halt reports only
    # what is cut after it.
    home = Home(Keeper())
    harness = filling(home)
    await started(harness, home)
    assert isinstance(harness.llm, FakeLLM)
    harness.llm.tool_calls = ()
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()  # cuts the call, and is answered
    await harness.play(300)
    await asyncio.sleep(0.05)  # past a tick of the monotonic clock (15.6 ms on Windows)
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    await harness.play(100)
    await harness.quit()
    assert spoken(harness)[-len(HALTED) :] == HALTED
    assert t("tool.interrupted", "fr") not in spoken(harness)


async def test_a_call_cut_before_a_pardon_is_said_unknown() -> None:
    # Second review of PR 3b: "Pardon ?" is no turn heard; the halt said in its window
    # still reports the call the first press cut.
    home = Home(Keeper())
    fill = ToolCallRequest(id="f1", name="pantry_fill", arguments={"list": "courses"})
    harness = Harness(
        llm=FakeLLM("C'est fait.", tool_calls=[fill]),
        heard="Remplis la liste.",
        tools=lambda: home.tools,
        min_confidence=0.6,
    )
    await started(harness, home)
    harness.transcriber.text, harness.transcriber.confidence = "Ah, tête tout.", 0.3
    await harness.ask()  # cuts the call; not understood: "Pardon ?"
    await harness.play(100)
    await asyncio.sleep(0.05)  # past a tick of the monotonic clock (15.6 ms on Windows)
    harness.transcriber.text, harness.transcriber.confidence = "Arrête tout.", 1.0
    await harness.ask()
    await harness.play(100)
    await harness.quit()
    assert t("stt.unsure", "fr") in spoken(harness)
    assert spoken(harness)[-len(CUT) :] == CUT


async def test_a_press_while_it_halts_still_stops_the_rings() -> None:
    # Third review of PR 3b: the halt and the rings' stop are one task kept to its end.
    keeper = Keeper()
    harness = Harness(tools=halting(keeper))
    await asyncio.sleep(0)
    registry = harness.registry
    assert registry is not None and registry.on_event is not None
    await registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)
    reached, gate = asyncio.Event(), asyncio.Event()
    halt, stops = registry.stop_everything, []

    async def slow_halt(**kwargs: Any) -> Any:
        reached.set()
        await gate.wait()
        return await halt(**kwargs)

    async def stop(*args: Any, **kwargs: Any) -> ToolOutcome:
        stops.append(args)
        return ToolOutcome(ToolStatus.FAILED, "the plugin is not running")

    registry.stop_everything = slow_halt  # type: ignore[method-assign]
    registry.stop = stop  # type: ignore[method-assign]
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    for _ in range(300):
        await harness.play(1, sleep=0.005)
        if reached.is_set():
            break
    assert reached.is_set()
    harness.keys.press()  # while it halts: cuts the turn
    await asyncio.sleep(0)
    harness.keys.release()
    await harness.play(10, sleep=0.005)
    gate.set()
    await harness.play(30, sleep=0.005)
    assert keeper.steps == ["hold", "pause"] and len(stops) == 1
    harness.transcriber.text = "Quelle heure est-il ?"  # the failure, told after it
    await harness.ask()
    await until(harness, lambda: t("halt.ring_not_stopped", "fr") in spoken(harness))
    await harness.quit()


async def test_a_ring_stop_that_raises_is_said_failed_and_logged(tmp_path: Path) -> None:
    harness = Harness(tools=halting(Keeper()), turn_log=TurnLog(tmp_path / "turns.jsonl"))
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)

    async def broken(*args: Any, **kwargs: Any) -> ToolOutcome:
        raise RuntimeError("not expected")

    harness.registry.stop = broken  # type: ignore[method-assign]
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    await until(harness, lambda: t("tool.failed", "fr") in spoken(harness))
    turns = tmp_path / "turns.jsonl"
    await until(harness, lambda: turns.exists() and "halt" in turns.read_text("utf-8"))
    await harness.quit()
    assert spoken(harness)[-1] == t("tool.failed", "fr")
    (line,) = [line for line in logged(tmp_path / "turns.jsonl") if line["kind"] == "halt"]
    assert line["answer"].endswith(t("tool.failed", "fr")) and not line["interrupted"]


@pytest.mark.parametrize("ending", ["failed", "stopped", "raised"])
async def test_a_ring_not_stopped_is_told_after_the_next_answer(
    monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    # Fourth review of PR 3b: a press during the silent wait cuts the halt's turn; the
    # ring that would not stop is never a silent failure (one that stopped is not told).
    speaking = watched(monkeypatch)
    harness = Harness(tools=halting(Keeper()))
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)
    released = asyncio.Event()

    async def slow_and_failing(*args: Any, **kwargs: Any) -> ToolOutcome:
        await released.wait()
        if ending == "raised":
            raise RuntimeError("not expected")
        if ending == "stopped":
            return ToolOutcome(ToolStatus.DONE, "stopped")
        return ToolOutcome(ToolStatus.FAILED, "the plugin is not running")

    harness.registry.stop = slow_and_failing  # type: ignore[method-assign]
    harness.transcriber.text = "Arrête tout."
    await harness.ask()
    await until(harness, lambda: spoken(harness)[-len(HALTED) :] == HALTED)
    await until(harness, lambda: speaking[-1:] == [False])  # waiting for the rings
    harness.keys.press()  # "Jarvis…" during the wait
    await asyncio.sleep(0)
    harness.keys.release()
    await harness.play(10, sleep=0.005)
    released.set()  # the stop fails, its turn gone
    await harness.play(10, sleep=0.005)
    harness.transcriber.text = "Quelle heure est-il ?"
    answers = harness.printed.count("first audio")
    await harness.ask()
    late = t("halt.ring_not_stopped", "fr")
    if ending == "stopped":  # the time said and played to its end: nothing came after it
        await until(harness, lambda: harness.printed.count("first audio") > answers)
        await harness.play(50, sleep=0.005)
    else:
        await until(harness, lambda: late in spoken(harness))
    await harness.quit()
    if ending == "stopped":
        assert spoken(harness)[-1].startswith("Il est") and late not in spoken(harness)
    else:
        *_, answer, note = spoken(harness)
        assert answer.startswith("Il est") and note == late  # the time, then this
        assert spoken(harness).count(late) == 1


async def test_a_failure_cut_while_it_is_said_is_told_again_once() -> None:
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
    failed = t("tool.failed", "fr")
    await until(harness, lambda: failed in spoken(harness))  # being said
    harness.keys.press()  # cuts it
    await asyncio.sleep(0)
    harness.keys.release()
    await harness.play(10, sleep=0.005)
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()
    late = t("halt.ring_not_stopped", "fr")
    await until(harness, lambda: late in spoken(harness))
    await harness.quit()
    assert spoken(harness).count(late) == 1
