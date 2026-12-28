"""`jarvis talk` (ticket P-04): ask by voice, hear the answer sentence by sentence, interrupt.

Fake sound card, key, transcriber, model and synthesizer: no audio device, model or GPU.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import re
import time
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jarvis.backends.fake import (
    FakeLLM,
    FakeSynthesizer,
    FakeTranscriber,
    FakeVoiceActivityDetector,
    FakeWakeWordDetector,
)
from jarvis.satellite import talk as talk_module
from jarvis.satellite.talk import Talk, TurnTimings, run_talk, summarize
from jarvis.services.memory.personality import system_prompt
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn_log import TurnLog, utc_now
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.plugin import PluginEvent, PluginServices, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.voice_hub.speakers import Identity, Outcome
from jarvis.shared.config import (
    AudioSettings,
    JarvisConfig,
    LLMSettings,
    TimerSettings,
    WakeWordSettings,
)
from jarvis.shared.engines import (
    AudioChunk,
    ChatMessage,
    EngineUnavailableError,
    LLMDelta,
    ToolCallRequest,
    ToolSpec,
)
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

from .fakes import FakeInput, FakeKeys, FakeOutput, device_table

SETTINGS = AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0)


class RecordingSynthesizer(FakeSynthesizer):
    """Records what it is asked to say; its speech is a constant 0.3, never silence."""

    def __init__(self) -> None:
        super().__init__()
        self.spoken: list[tuple[str, str]] = []

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.spoken.append((text, lang))
        async for chunk in super().synthesize(text, lang, voice):
            yield AudioChunk(chunk.samples + 0.3, chunk.sample_rate)


class EndlessLLM:
    """Writes one sentence every 10 ms until stopped; records whether it was closed."""

    def __init__(self) -> None:
        self.closed = False

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        try:
            for index in range(1000):
                await asyncio.sleep(0.01)
                yield LLMDelta(text=f"Phrase numéro {index}. ")
            yield LLMDelta(finish_reason="stop")
        finally:
            self.closed = True


# Rings every 50 ms, for at most 10 s: the settings' minimum (2 s) is for people, not tests.
FAST_RINGS = TimerSettings.model_construct(ring_interval_s=0.05, ring_timeout_s=10.0)


def load_tools(memory: FactStore | None = None) -> ToolRegistry:
    """The plugins in this process: the timers plugin's own timers ring through `talk`,
    as its events do over MCP (M2-03). The fake members are adults (M3-04)."""
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST_RINGS)
    memory = memory or FactStore(":memory:")
    policy = Policy(roles={"prf_a": "adult", "prf_b": "adult"})
    return ToolRegistry.load(
        PluginServices(config=config, memory=memory), in_process=True, policy=policy
    )


def timer_call(minutes: float = 0.001, label: str = "pâtes") -> FakeLLM:
    start = ToolCallRequest(
        id="c1", name="timer_start", arguments={"label": label, "minutes": minutes}
    )
    return FakeLLM(tool_calls=[start])


class Harness:
    def __init__(
        self,
        *,
        llm: Any = None,
        synthesizer: Any = None,
        heard: str = "Quelle heure est-il à Tokyo ?",
        warm_up: bool = False,
        tools: bool | Callable[[], ToolRegistry] = False,
        memory: FactStore | None = None,
        assistant_name: str = "Jarvis",
        personality: str = "",
        turn_log: TurnLog | None = None,
        trial_log: TrialLog | None = None,
        settings: AudioSettings = SETTINGS,
        detector: FakeVoiceActivityDetector | None = None,
        wake_word: FakeWakeWordDetector | None = None,
        timezone: str | None = None,
        confidence: float = 1.0,
        min_confidence: float = 0.0,
        identify: Any = None,
        names: Any = None,
        pause: Any = None,
        clock: Any = None,
    ):
        self.input, self.output, self.keys = FakeInput(), FakeOutput(), FakeKeys()
        self.out = io.StringIO()
        self.registry: ToolRegistry | None = None  # with `tools`: where events come from
        self._tools = tools  # True: the plugins in this process; or the registry to load
        self.llm = llm if llm is not None else FakeLLM("Il est dix heures. Bonne journée.")
        self.synthesizer = synthesizer if synthesizer is not None else RecordingSynthesizer()
        self.transcriber = FakeTranscriber(text=heard)
        self.transcriber.confidence = confidence
        self.task = asyncio.ensure_future(
            run_talk(
                settings,
                device_table(),
                keys=self.keys,
                transcriber=self.transcriber,
                llm=self.llm,
                synthesizer=self.synthesizer,
                languages=["fr"],
                assistant_name=assistant_name,
                open_input=self.input,
                open_output=self.output,
                out=self.out,
                warm_up=warm_up,
                tools=(lambda: self._load(memory)) if tools else None,
                timer_settings=FAST_RINGS,
                memory=memory,
                personality=personality,
                turn_log=turn_log,
                trial_log=trial_log,
                detector=detector,
                wake_word=wake_word,
                wake_settings=WakeWordSettings(enabled=True, pre_roll_s=0.5),
                timezone=timezone,
                min_confidence=min_confidence,
                identify=identify,
                names=names,
                pause=pause,
                clock=clock if clock is not None else utc_now,
            )
        )
        self.played: list[np.ndarray] = []

    def _load(self, memory: FactStore | None) -> ToolRegistry:
        self.registry = self._tools() if callable(self._tools) else load_tools(memory)
        return self.registry

    async def ask(self) -> None:
        await asyncio.sleep(0)
        self.keys.press()
        await asyncio.sleep(0)
        for _ in range(25):  # 0.5 s of speech at 48 kHz, 4 channels
            self.input.feed(np.full((960, 4), 0.2, np.float32))
        await asyncio.sleep(0)
        self.keys.release()

    async def play(self, steps: int, *, sleep: float = 0) -> None:
        for _ in range(steps):
            await asyncio.sleep(sleep)
            self.played.append(self.output.pull(480))

    async def quit(self) -> list[TurnTimings]:
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        return self.task.result() if not self.task.cancelled() else []

    @property
    def printed(self) -> str:
        return self.out.getvalue()


async def test_a_question_is_answered_aloud_sentence_by_sentence() -> None:
    harness = Harness()
    await harness.ask()
    await harness.play(300)
    await harness.quit()

    assert harness.synthesizer.spoken == [("Il est dix heures.", "fr"), ("Bonne journée.", "fr")]
    (messages,) = harness.llm.requests
    assert messages[0].role == "system" and "Jarvis" in messages[0].content
    assert messages[-1] == ChatMessage(role="user", content="Quelle heure est-il à Tokyo ?")
    audio = np.concatenate(harness.played)
    assert np.count_nonzero(audio > 0.2) > 4_000  # the speaker received the speech
    printed = harness.printed
    assert "you: Quelle heure est-il à Tokyo ?" in printed
    assert "jarvis: Il est dix heures." in printed
    assert "first token" in printed and "first audio" in printed
    assert "1 answers: first audio median" in printed  # summary on quit
    assert harness.keys.stopped and harness.output.stream.closed


async def test_the_question_carries_the_households_date_and_time() -> None:
    # M1-12: without the date, the model got ages wrong and made up the time.
    harness = Harness(timezone="Europe/Brussels")
    await harness.ask()
    await harness.play(300)
    await harness.quit()

    (messages,) = harness.llm.requests
    clock, question = messages[-1].content.split("\n\n")
    assert clock.startswith('<data source="clock">') and '"Europe/Brussels"' in clock
    assert question == "Quelle heure est-il à Tokyo ?"
    assert "<data" not in harness.printed  # shown and logged: the question alone


async def test_the_next_question_carries_the_previous_exchange() -> None:
    harness = Harness()
    await harness.ask()
    await harness.play(300)
    await harness.ask()
    await harness.play(300)
    await harness.quit()

    _, second = harness.llm.requests
    assert [m.role for m in second] == ["system", "user", "assistant", "user"]
    assert second[2].content == "Il est dix heures. Bonne journée."


async def test_pressing_the_key_while_jarvis_speaks_stops_everything() -> None:
    llm, synthesizer = EndlessLLM(), RecordingSynthesizer()
    harness = Harness(llm=llm, synthesizer=synthesizer)
    await harness.ask()
    await harness.play(20, sleep=0.01)  # a few sentences are spoken
    assert synthesizer.spoken and not llm.closed
    assert (harness.played[-1] > 0.2).any()

    harness.keys.press()  # barge-in
    for _ in range(5):
        await asyncio.sleep(0.01)
    spoken = len(synthesizer.spoken)
    await harness.play(10, sleep=0.01)

    assert llm.closed  # generation stopped
    assert len(synthesizer.spoken) == spoken  # no more synthesis
    assert not harness.played[-1].any()  # the speaker is silent
    assert "(interrupted)" in harness.printed
    harness.keys.release()
    await harness.quit()


async def test_an_unavailable_model_gets_a_spoken_apology() -> None:
    synthesizer = RecordingSynthesizer()
    harness = Harness(llm=FakeLLM(available=False), synthesizer=synthesizer)
    await harness.ask()
    await harness.play(300)
    await harness.quit()

    assert synthesizer.spoken == [(t("error.engine_unavailable", "fr"), "fr")]
    assert "unavailable" in harness.printed


async def test_numbers_are_spoken_as_words_and_shown_as_written() -> None:
    # P-04b: "-0,3 °C" was read "moins, zéro, trois, degré C".
    harness = Harness(llm=FakeLLM("Demain, il fera entre -0,3 et 2,5 °C."))
    await harness.ask()
    await harness.play(300)
    await harness.quit()

    spoken = " ".join(text for text, _ in harness.synthesizer.spoken)
    assert "entre moins 0 virgule 3 et 2 virgule 5 degrés" in spoken
    assert "°" not in spoken
    assert "-0,3 et 2,5 °C" in harness.printed


async def test_a_broken_synthesizer_does_not_stop_the_loop() -> None:
    harness = Harness(synthesizer=FakeSynthesizer(available=False))
    await harness.ask()
    await harness.play(50)
    await harness.ask()
    await harness.play(50)
    await harness.quit()

    assert len(harness.llm.requests) == 2
    assert harness.printed.count("fake synthesizer is unavailable") >= 2


async def test_silence_is_not_sent_to_the_model() -> None:
    harness = Harness(heard="")
    await harness.ask()
    await harness.play(50)
    await harness.quit()

    assert harness.llm.requests == []
    assert "(nothing heard)" in harness.printed


async def test_the_model_is_warmed_up_before_the_first_question() -> None:
    harness = Harness(warm_up=True)
    await asyncio.sleep(0.05)
    # Loads the model and caches the system prompt: the first answer is not a cold start.
    (warm_up,) = harness.llm.requests
    assert warm_up[0].role == "system" and "Jarvis" in warm_up[0].content
    assert "Warming up" in harness.printed
    await harness.quit()
    assert harness.synthesizer.spoken == []  # nothing is said


async def test_the_warm_up_caches_the_prompt_with_what_the_plugins_do() -> None:
    # M1-15: the registry is built first, so the cached prompt is the one questions use.
    harness = Harness(warm_up=True, tools=True)
    await asyncio.sleep(0.05)
    (warm_up,) = harness.llm.requests
    assert "donner la météo" in warm_up[0].content
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    assert harness.llm.requests[1][0].content == warm_up[0].content


async def test_an_unavailable_model_at_warm_up_does_not_stop_the_loop() -> None:
    synthesizer = RecordingSynthesizer()
    harness = Harness(llm=FakeLLM(available=False), synthesizer=synthesizer, warm_up=True)
    await asyncio.sleep(0.05)
    assert "unavailable" in harness.printed
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    assert synthesizer.spoken == [(t("error.engine_unavailable", "fr"), "fr")]


async def test_a_timer_is_started_confirmed_rings_and_stops_on_stop() -> None:
    llm = timer_call()
    harness = Harness(llm=llm, heard="Mets un minuteur pour les pâtes.", tools=True)
    await harness.ask()
    await harness.play(100)
    assert harness.synthesizer.spoken == [("C'est parti pour une seconde, minuteur pâtes.", "fr")]
    (messages,) = llm.requests
    assert messages[-1].content == "Mets un minuteur pour les pâtes."

    await harness.play(350, sleep=0.005)  # ends after 1 s; each ring lasts ~0.85 s of audio
    rings = harness.synthesizer.spoken.count(("Le minuteur pâtes est terminé.", "fr"))
    assert rings >= 2
    assert "(timer pâtes ringing)" in harness.printed

    harness.transcriber.text = "Stop."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    assert ("Minuteur pâtes arrêté.", "fr") in harness.synthesizer.spoken
    assert len(llm.requests) == 1  # "stop" never reached the model
    rings = harness.synthesizer.spoken.count(("Le minuteur pâtes est terminé.", "fr"))
    await harness.play(20, sleep=0.01)
    assert harness.synthesizer.spoken.count(("Le minuteur pâtes est terminé.", "fr")) == rings
    await harness.quit()


async def test_a_timer_without_a_name_rings_without_one() -> None:
    harness = Harness(llm=timer_call(label="minuteur"), heard="Mets un minuteur.", tools=True)
    await harness.ask()
    await harness.play(350, sleep=0.005)
    await harness.quit()
    assert harness.synthesizer.spoken[0] == ("C'est parti pour une seconde.", "fr")
    assert ("Le minuteur est terminé.", "fr") in harness.synthesizer.spoken


async def test_the_next_question_sees_the_tools_of_the_previous_turn() -> None:
    llm = timer_call(minutes=10)
    harness = Harness(llm=llm, heard="Mets un minuteur pour les pâtes.", tools=True)
    await harness.ask()
    await harness.play(100)
    await harness.ask()
    await harness.play(100)
    await harness.quit()

    _, second = llm.requests
    assert [m.role for m in second] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert second[2].tool_calls[0].name == "timer_start"
    assert second[4].content == "C'est parti pour 10 minutes, minuteur pâtes."


async def test_stop_with_nothing_ringing_does_not_reach_the_model() -> None:
    harness = Harness(heard="Stop.", tools=True)
    await harness.ask()
    await harness.play(30)
    await harness.quit()
    assert harness.llm.requests == [] and harness.synthesizer.spoken == []
    # Its timings are printed too (M1-03): heard and decided, nothing to say.
    after_stop = harness.printed.split("(stop)")[1]
    assert re.search(
        r"transcript \d+ ms \| first token - \| first sentence - \| first audio -", after_stop
    )


async def test_turning_off_the_alarm_stops_a_ring_but_else_reaches_the_model() -> None:
    llm = timer_call()
    harness = Harness(llm=llm, heard="Mets un minuteur pour les pâtes.", tools=True)
    await harness.ask()
    await harness.play(350, sleep=0.005)  # it rings after 1 s
    harness.transcriber.text = "Coupe le réveil."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert ("Minuteur pâtes arrêté.", "fr") in harness.synthesizer.spoken
    assert len(llm.requests) == 1  # stopped without the model


async def test_turning_off_the_alarm_with_nothing_ringing_is_a_request() -> None:
    harness = Harness(heard="Coupe le réveil.", tools=True)
    await harness.ask()
    await harness.play(30)
    await harness.quit()
    assert len(harness.llm.requests) == 1  # the model cancels tomorrow's alarm
    assert "(stop)" not in harness.printed


class Later:
    """`talk`'s view of time, moved forward: Jarvis waited that long for an answer."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def monotonic(self) -> float:
        return time.monotonic() + self.seconds

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)  # the rest of `time`, as it is


def reminder_call(minutes: float = 0.003) -> FakeLLM:
    set_ = ToolCallRequest(
        id="c1", name="reminder_set", arguments={"text": "appeler le garage", "minutes": minutes}
    )
    return FakeLLM(tool_calls=[set_])


async def test_c_est_note_two_minutes_after_a_reminder_spares_the_second_telling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M2-07: a reminder stays answerable until its second telling (`answerable_s`).
    llm = reminder_call()
    harness = Harness(llm=llm, heard="Rappelle-moi d'appeler le garage.", tools=True)
    await harness.ask()
    await told(harness)  # set, then said after 0.2 s
    monkeypatch.setattr(talk_module, "time", Later(120))  # beyond a timer's 60 s
    harness.transcriber.text = "C'est noté."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert ("C'est noté.", "fr") in harness.synthesizer.spoken
    assert len(llm.requests) == 1  # heard as "stop", not sent to the model


async def test_c_est_note_after_the_reminder_s_window_is_a_remark_for_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = reminder_call()
    harness = Harness(llm=llm, heard="Rappelle-moi d'appeler le garage.", tools=True)
    await harness.ask()
    await harness.play(100, sleep=0.005)
    monkeypatch.setattr(talk_module, "time", Later(400))  # its second telling is past
    harness.transcriber.text = "C'est noté."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert len(llm.requests) == 2  # nothing to answer any more: a remark


async def told(harness: Harness) -> None:
    """Play until the reminder was said, to its end: a key press before then interrupts
    it, and an interrupted reminder is not acknowledged."""
    for _ in range(1000):
        await harness.play(1, sleep=0.005)
        if ("Rappel : appeler le garage.", "fr") in harness.synthesizer.spoken:
            await harness.play(100, sleep=0.005)
            return
    raise AssertionError("the reminder was not said")


async def test_coupe_le_reveil_minutes_after_a_reminder_is_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review of M2-07: a reminder waiting for its "merci" does not ring; "coupe le réveil"
    # cancels tomorrow's alarm through the model, as with nothing ringing (M2-06).
    llm = reminder_call()
    harness = Harness(llm=llm, heard="Rappelle-moi d'appeler le garage.", tools=True)
    await harness.ask()
    await told(harness)
    monkeypatch.setattr(talk_module, "time", Later(120))
    harness.transcriber.text = "Coupe le réveil."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert len(llm.requests) == 2
    assert ("C'est noté.", "fr") not in harness.synthesizer.spoken


async def test_d_accord_after_another_turn_is_not_the_reminder_s_merci() -> None:
    # Review of M2-07: once another question was answered, "d'accord" answers that one.
    llm = reminder_call()
    harness = Harness(llm=llm, heard="Rappelle-moi d'appeler le garage.", tools=True)
    await harness.ask()
    await told(harness)
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()
    await harness.play(30, sleep=0.01)
    harness.transcriber.text = "D'accord."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    # "Quelle heure est-il ?" is answered by the fast path: "D'accord." reached the model.
    assert [m.content for m in llm.requests[-1] if m.role == "user"][-1] == "D'accord."
    assert ("C'est noté.", "fr") not in harness.synthesizer.spoken


async def test_after_a_reminder_a_bare_merci_is_heard_without_a_tap() -> None:
    # Review of M2-07: the reminder heard to the end opens the follow-up window.
    llm = reminder_call(minutes=0.05)  # in 3 s: after the answer's window closed
    harness = Harness(
        llm=llm,
        heard="Rappelle-moi d'appeler le garage.",
        tools=True,
        settings=VOICE,
        detector=FakeVoiceActivityDetector(),
    )
    await say(harness, tap=True)
    await answered(harness, llm, 1)
    for _ in range(60):  # 1.2 s of silence: the answer's window closes unused
        harness.input.feed(np.zeros((960, 4), np.float32))
    await harness.play(50, sleep=0.002)
    assert harness.printed.count("(follow-up: listening for 1 s)") == 1
    await told(harness)
    for _ in range(500):  # until the reminder was played to its end
        await harness.play(1, sleep=0.005)
        if harness.printed.count("(follow-up: listening for 1 s)") == 2:
            break
    assert harness.printed.count("(follow-up: listening for 1 s)") == 2  # the reminder's
    harness.transcriber.text = "Merci."
    await say(harness, tap=False)
    for _ in range(300):
        await harness.play(1, sleep=0.005)
        if ("C'est noté.", "fr") in harness.synthesizer.spoken:
            break
    await harness.quit()
    assert ("C'est noté.", "fr") in harness.synthesizer.spoken
    assert len(llm.requests) == 1


async def test_two_reminders_due_together_are_both_said() -> None:
    # Second review of M2-07: the first one's follow-up window must not silence the next.
    calls = [
        ToolCallRequest(id=f"c{i}", name="reminder_set", arguments={"text": text, "minutes": 0.003})
        for i, text in enumerate(["appeler le garage", "sortir le linge"])
    ]
    llm = FakeLLM(tool_calls=calls)
    harness = Harness(
        llm=llm,
        heard="Rappelle-moi le garage et le linge.",
        tools=True,
        settings=VOICE,
        detector=FakeVoiceActivityDetector(),
    )
    await say(harness, tap=True)
    wanted = {("Rappel : appeler le garage.", "fr"), ("Rappel : sortir le linge.", "fr")}
    deadline = time.monotonic() + 15  # a loaded machine runs fewer rounds per second
    while time.monotonic() < deadline:
        harness.input.feed(np.zeros((960, 4), np.float32))  # silence: the window closes
        await harness.play(1, sleep=0.005)
        if wanted <= set(harness.synthesizer.spoken):
            break
    await harness.quit()
    assert wanted <= set(harness.synthesizer.spoken)


async def test_merci_after_another_turn_does_not_spare_the_second_telling() -> None:
    # Second review of M2-07: "merci" is always "stop", but not the reminder's "merci"
    # once another question was answered.
    llm = reminder_call()
    harness = Harness(llm=llm, heard="Rappelle-moi d'appeler le garage.", tools=True)
    await harness.ask()
    await told(harness)
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()
    await harness.play(30, sleep=0.01)
    harness.transcriber.text = "Merci."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert ("C'est noté.", "fr") not in harness.synthesizer.spoken


async def test_c_est_note_after_a_pardon_still_answers_the_reminder() -> None:
    # Second review of M2-07: asking again is not a turn that moves on.
    llm = reminder_call()
    harness = Harness(
        llm=llm, heard="Rappelle-moi d'appeler le garage.", tools=True, min_confidence=0.6
    )
    await harness.ask()
    await told(harness)
    harness.transcriber.confidence = 0.3  # noise: "Pardon ?"
    harness.transcriber.text = "Cette note."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    harness.transcriber.confidence = 1.0
    harness.transcriber.text = "C'est noté."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert ("C'est noté.", "fr") in harness.synthesizer.spoken
    assert len(llm.requests) == 1


GARAGE = ("Rappel : appeler le garage.", "fr")
LINGE = ("Rappel : sortir le linge.", "fr")


def reminder_due(text: str = "appeler le garage", ring_id: str = "r_a", for_s: float = 300) -> Any:
    return PluginEvent(
        event_id=f"e_{uuid.uuid4().hex[:8]}",
        kind="ring",
        message="reminder.due",
        values={"text": text},
        lang="fr",
        ring_id=ring_id,
        answerable_s=for_s,
    )


async def speaking(harness: Harness) -> None:
    """The key held, and speech heard: the person is talking to Jarvis."""
    harness.keys.press()
    await asyncio.sleep(0)
    for _ in range(25):
        harness.input.feed(np.full((960, 4), 0.2, np.float32))
    await asyncio.sleep(0.01)


async def test_merci_while_a_reminder_waits_does_not_drop_it() -> None:
    # Third review of M2-07: a reminder due while the person speaks waits; their "merci"
    # (to something else) is not its acknowledgement.
    harness = Harness(llm=FakeLLM("Il est dix heures."), tools=True, heard="Merci.")
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await speaking(harness)
    await harness.registry.on_event("reminders", reminder_due())
    await asyncio.sleep(0.01)
    harness.keys.release()
    await harness.play(200, sleep=0.005)
    await harness.quit()
    assert GARAGE in harness.synthesizer.spoken


async def test_a_press_during_the_first_of_two_reminders_does_not_drop_the_second() -> None:
    harness = Harness(llm=FakeLLM("Il est dix heures."), tools=True, heard="Stop.")
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("reminders", reminder_due())
    await harness.registry.on_event("reminders", reminder_due("sortir le linge", "r_b"))
    for _ in range(2000):
        await asyncio.sleep(0.001)
        if "(reminder)" in harness.printed:
            break
    await harness.play(2, sleep=0.002)
    await harness.ask()  # the key, over the first reminder: "stop" answers it
    await harness.play(400, sleep=0.005)
    await harness.quit()
    assert LINGE in harness.synthesizer.spoken


async def test_a_reminder_never_said_while_busy_is_said_after_the_next_answer() -> None:
    harness = Harness(llm=FakeLLM("Il est dix heures."), tools=True, heard="Quelle heure est-il ?")
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await speaking(harness)  # longer than the reminder can wait
    await harness.registry.on_event("reminders", reminder_due(for_s=0.3))
    await asyncio.sleep(0.4)
    harness.keys.release()
    await harness.play(300, sleep=0.005)
    await harness.quit()
    after = ("Je devais aussi vous rappeler ceci : appeler le garage.", "fr")
    assert after in harness.synthesizer.spoken


async def test_a_reminder_told_again_replaces_its_note() -> None:
    # Fourth review of M2-07: the note never repeats a reminder told again since.
    harness = Harness(llm=FakeLLM("Il est dix heures."), tools=True, heard="Quelle heure est-il ?")
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await speaking(harness)
    await harness.registry.on_event("reminders", reminder_due(for_s=0.3))
    await asyncio.sleep(0.4)  # given up: a note waits for the next answer
    await harness.registry.on_event("reminders", reminder_due())  # its second telling
    harness.keys.release()
    deadline = time.monotonic() + 15  # a loaded machine runs fewer rounds per second
    while GARAGE not in harness.synthesizer.spoken and time.monotonic() < deadline:
        await harness.play(1, sleep=0.005)
    await harness.play(100, sleep=0.005)  # time for a note, were one left
    await harness.quit()
    assert GARAGE in harness.synthesizer.spoken
    after = ("Je devais aussi vous rappeler ceci : appeler le garage.", "fr")
    assert after not in harness.synthesizer.spoken


async def test_a_telling_that_comes_while_the_first_waits_is_not_lost() -> None:
    # Review of M2-08: the second telling came while the first still waited for the person
    # to finish, was taken for a ring still playing and dropped; only the note was left.
    harness = Harness(llm=FakeLLM("Il est dix heures."), tools=True, heard="Quelle heure est-il ?")
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await speaking(harness)
    await harness.registry.on_event("reminders", reminder_due(for_s=0.3))
    await asyncio.sleep(0.1)  # the first telling still waits
    await harness.registry.on_event("reminders", reminder_due())  # its second telling
    await asyncio.sleep(0.5)  # past the first telling's deadline
    harness.keys.release()
    deadline = time.monotonic() + 15  # a loaded machine runs fewer rounds per second
    while GARAGE not in harness.synthesizer.spoken and time.monotonic() < deadline:
        await harness.play(1, sleep=0.005)
    await harness.play(100, sleep=0.005)
    await harness.quit()
    assert GARAGE in harness.synthesizer.spoken
    after = ("Je devais aussi vous rappeler ceci : appeler le garage.", "fr")
    assert after not in harness.synthesizer.spoken


class GatedSpeaker:
    """Plays at once, except the second sound (a telling's words), which waits for `gate`."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.calls = 0

    async def play(self, chunks: AsyncIterable[AudioChunk]) -> bool:
        async for _chunk in chunks:
            pass
        self.calls += 1
        if self.calls == 2:
            await self.gate.wait()
        return True

    def stop(self) -> None:
        pass


async def test_a_telling_at_the_end_of_the_previous_one_is_still_tracked() -> None:
    # Third review of M2-08: the end of the first telling's task forgot the second's, which
    # then could be neither stopped nor silenced when Jarvis closes.
    speaker = GatedSpeaker()
    talk = Talk(
        llm=FakeLLM("x"),
        synthesizer=FakeSynthesizer(),
        speaker=speaker,
        conversation=Conversation(system="s"),
        out=io.StringIO(),
    )
    await talk.on_event("reminders", reminder_due())
    while speaker.calls < 2:
        await asyncio.sleep(0.01)

    def second_telling() -> None:  # as the plugin reader's step: no await to its end
        with pytest.raises(StopIteration):  # `on_event` never awaits
            talk.on_event("reminders", reminder_due()).send(None)

    talk._listening = True  # the person speaks: the second telling waits
    speaker.gate.set()  # the first telling ends, the second comes in the same iteration
    asyncio.get_running_loop().call_soon(second_telling)
    await asyncio.sleep(0.05)
    assert "r_a" in talk._playing  # the bug: forgotten here
    await talk.close()
    assert not talk._playing


async def test_stop_while_a_timer_rings_times_its_confirmation() -> None:
    harness = Harness(llm=timer_call(), heard="Mets un minuteur pour les pâtes.", tools=True)
    await harness.ask()
    await harness.play(350, sleep=0.005)  # the timer rings after 1 s
    harness.transcriber.text = "Stop."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    after_stop = harness.printed.split("(stop)")[1]
    assert re.search(r"first token - \| first sentence - \| first audio \d+ ms", after_stop)


async def test_the_model_is_offered_the_tools() -> None:
    harness = Harness(tools=True)
    await harness.ask()
    await harness.play(100)
    await harness.quit()
    assert harness.synthesizer.spoken[0] == ("Il est dix heures.", "fr")
    # Within the budget (ADR 0004 as amended in M2-05), every tool is offered.
    offered = set(harness.llm.offered[0])
    assert {"time_now", "timer_start", "timer_cancel", "timer_list", "list_add"} <= offered


def test_summary_reports_the_median_first_audio() -> None:
    timings = [
        TurnTimings(200, 500, 700, 900),
        TurnTimings(200, 500, 700, 1100),
        TurnTimings(200, 500, 700, 2500),
        TurnTimings(200, 500, 700, 300, interrupted=True),  # not counted
        TurnTimings(200),  # nothing played
    ]
    summary = summarize(timings)
    assert "3 answers" in summary and "1100 ms" in summary and "met" in summary


def test_in_voice_mode_the_verdict_counts_the_silence_that_ended_the_question() -> None:
    # The budget of 1.8 s starts when the voice stops (technical spec, section 5); the
    # timings start 500 ms later, at the end of the silence (M1-06).
    timings = [TurnTimings(200, 500, 700, 1100), TurnTimings(200, 500, 700, 1500)]
    summary = summarize(timings, detection_ms=500)
    assert "1300 ms after the end of speech was detected" in summary
    assert "1800 ms after the voice stopped" in summary and "not met" in summary


def test_summary_without_answers() -> None:
    assert summarize([]) == "No answer played."


def test_engine_error_type_is_reexported() -> None:
    assert issubclass(EngineUnavailableError, RuntimeError)


async def test_a_remembered_fact_is_used_in_the_next_question() -> None:
    # P-06: "souviens-toi que..." stores the fact; the next turn sends it with the question.
    memory = FactStore(":memory:")
    llm = FakeLLM("ton frère s'appelle Antoine")  # words the fact, then answers
    harness = Harness(
        llm=llm, heard="Souviens-toi que mon frère s'appelle Antoine.", tools=True, memory=memory
    )
    await harness.ask()
    await harness.play(100)
    assert harness.synthesizer.spoken == [("C'est noté : ton frère s'appelle Antoine.", "fr")]

    harness.transcriber.text = "Comment s'appelle mon frère ?"
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    question = llm.requests[-1][-1]
    assert question.role == "user"
    assert question.content.startswith('<data source="memory"')
    assert question.content.endswith("Comment s'appelle mon frère ?")


async def test_the_personality_core_and_the_name_make_the_system_prompt() -> None:
    # P-07: changing assistant_name changes how Jarvis refers to itself.
    core = "## Identity\n\n- You are {assistant_name}, the household's butler.\n"
    harness = Harness(assistant_name="Alfred", personality=core)
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    system = harness.llm.requests[0][0].content
    assert system.startswith("## Identity\n\n- You are Alfred, the household's butler.")
    assert system.endswith(system_prompt("", "Alfred", "fr", capabilities=[]))  # no tools


async def test_the_system_prompt_says_what_the_loaded_plugins_let_jarvis_do() -> None:
    # M1-15: the registry is built before the prompt, and the prompt names its plugins.
    harness = Harness(tools=True)
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    system = harness.llm.requests[0][0].content
    assert "donner la météo" in system and "gérer des minuteurs" in system
    assert t("prompt.no_tools", "fr") not in system


# --- Turn log and trial log (ticket P-08) ---------------------------------------------------

NOW = datetime(2026, 12, 7, 18, 0, tzinfo=UTC)


def logged(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_each_turn_is_written_with_its_timings_and_tools(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl", model="m", voice="v", clock=lambda: NOW)
    started = datetime.now(UTC)  # the talk loop dates the end of speech with the real clock
    harness = Harness(
        llm=timer_call(minutes=10), heard="Mets un minuteur pour les pâtes.", tools=True,
        turn_log=turns,
    )  # fmt: skip
    await harness.ask()
    await harness.play(100)
    harness.transcriber.text = "Stop."
    await harness.ask()
    await harness.play(30)
    await harness.quit()

    answer, stop = logged(turns.path)
    assert answer["kind"] == "answer" and answer["question"] == "Mets un minuteur pour les pâtes."
    assert answer["fast_intent"] is None  # the model chose the call
    assert answer["answer"] == "C'est parti pour 10 minutes, minuteur pâtes."
    assert answer["tools"] == [
        {
            "name": "timer_start",
            "arguments": {"label": "pâtes", "minutes": 10},
            "status": "done",
            "summary": "timer started for 600 s",  # what the tool answered (M1-10)
            "data": {},
        }
    ]
    # End of speech, then every stage after it (acceptance criterion of P-08).
    assert started <= datetime.fromisoformat(answer["ended_at"]) <= datetime.now(UTC)
    stages = [answer[key] for key in ("stt_ms", "first_sentence_ms", "first_audio_ms")]
    assert all(isinstance(ms, float) for ms in stages) and stages == sorted(stages)
    assert (answer["model"], answer["voice"], answer["interrupted"]) == ("m", "v", False)
    assert stop["kind"] == "stop" and stop["first_audio_ms"] is None


async def test_an_interrupted_turn_is_written_as_interrupted(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(llm=EndlessLLM(), turn_log=turns)
    await harness.ask()
    await harness.play(20, sleep=0.01)
    await harness.ask()  # pressing the key cuts the answer
    await harness.play(5)
    await harness.quit()
    assert logged(turns.path)[0]["interrupted"] is True


async def test_that_did_not_work_copies_the_previous_exchange(tmp_path: Path) -> None:
    turns, trials = TurnLog(tmp_path / "turns.jsonl"), TrialLog(tmp_path / "trial-log.md")
    harness = Harness(turn_log=turns, trial_log=trials, tools=True)
    await harness.ask()
    await harness.play(100)
    harness.transcriber.text = "Jarvis, note que ça n'a pas marché."
    await harness.ask()
    await harness.play(30)
    await harness.ask()  # the same exchange is noted only once
    await harness.play(30)
    await harness.quit()

    answer, trial, again = logged(turns.path)
    (row,) = [line for line in trials.path.read_text(encoding="utf-8").splitlines()[-1:]]
    assert "Quelle heure est-il à Tokyo ?" in row and "Il est dix heures. Bonne journée." in row
    assert answer["id"] in row and trial["kind"] == again["kind"] == "trial"
    assert harness.synthesizer.spoken[-2:] == [
        (t("trial.noted", "fr"), "fr"),
        (t("trial.already", "fr"), "fr"),
    ]
    assert len(harness.llm.requests) == 1  # never sent to the model, never remembered


async def test_that_did_not_work_before_any_exchange(tmp_path: Path) -> None:
    trials = TrialLog(tmp_path / "trial-log.md")
    harness = Harness(heard="Ça n'a pas marché.", trial_log=trials)
    await harness.ask()
    await harness.play(30)
    await harness.quit()
    assert harness.synthesizer.spoken == [(t("trial.nothing_to_note", "fr"), "fr")]
    assert not trials.path.exists() and harness.llm.requests == []


async def test_a_press_without_a_question_lets_a_timer_ring_again() -> None:
    # A press that makes no question (too short here; in voice mode, nothing said before
    # the timeout) must not leave Jarvis deaf to its own timers (review of M1-06).
    settings = AudioSettings(host_api="wasapi", min_utterance_s=0.3, pre_roll_s=0.0)
    harness = Harness(llm=timer_call(minutes=0.02), tools=True, settings=settings)
    await asyncio.sleep(0)
    harness.keys.press()
    await asyncio.sleep(0.35)  # the question lasts more than min_utterance_s
    for _ in range(25):
        harness.input.feed(np.full((960, 4), 0.2, np.float32))
    await asyncio.sleep(0)
    harness.keys.release()
    for _ in range(100):  # until the timer of 1.2 s is confirmed
        await harness.play(1, sleep=0.005)
        if harness.synthesizer.spoken:
            break
    assert harness.synthesizer.spoken
    harness.keys.press()
    await asyncio.sleep(0)
    harness.keys.release()  # at once: abandoned
    await harness.play(400, sleep=0.005)
    await harness.quit()

    assert "(timer pâtes ringing)" in harness.printed


# --- Rings as events (M2-03) ---------------------------------------------------------------


def event(kind: str = "ring", message: str = "timer.done", ring_id: str | None = "timer_a") -> Any:
    values = {"name": "pâtes"}
    return PluginEvent(
        event_id=f"e_{uuid.uuid4().hex[:8]}",
        kind=kind,  # type: ignore[arg-type]
        message=message,
        values=values,
        lang="fr",
        ring_id=ring_id if kind == "ring" else None,
    )


async def test_a_ring_after_stop_is_ignored() -> None:
    harness = Harness(
        llm=timer_call(minutes=10), heard="Mets un minuteur pour les pâtes.", tools=True
    )
    await harness.ask()
    await harness.play(100)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)
    assert harness.synthesizer.spoken.count(("Le minuteur pâtes est terminé.", "fr")) == 1

    harness.transcriber.text = "Stop."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.registry.on_event("time_and_timers", event())  # sent before "stop" arrived
    await harness.play(100, sleep=0.002)
    await harness.quit()
    assert harness.synthesizer.spoken.count(("Le minuteur pâtes est terminé.", "fr")) == 1


async def test_a_stop_that_fails_says_so() -> None:
    harness = Harness(tools=True)
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await harness.play(100, sleep=0.002)

    async def plugin_down(*args: Any, **kwargs: Any) -> ToolOutcome:
        return ToolOutcome(ToolStatus.FAILED, "the plugin is not running")

    harness.registry.stop = plugin_down  # type: ignore[method-assign]
    harness.transcriber.text = "Stop."
    await harness.ask()
    await harness.play(30, sleep=0.01)
    await harness.quit()
    assert (t("tool.failed", "fr"), "fr") in harness.synthesizer.spoken


async def test_no_ring_starts_once_jarvis_is_stopping() -> None:
    harness = Harness(tools=True)
    await asyncio.sleep(0)
    await harness.quit()
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event())
    await asyncio.sleep(0.05)
    assert "ringing" not in harness.printed and harness.synthesizer.spoken == []


async def test_a_missed_timer_is_said_after_the_next_answer() -> None:
    harness = Harness(tools=True)
    await asyncio.sleep(0)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", event("message", "timer.missed"))
    await harness.play(30, sleep=0.002)
    assert harness.synthesizer.spoken == []  # not on its own: at the next turn
    await harness.ask()
    await harness.play(200)
    await harness.ask()
    await harness.play(200)
    await harness.quit()
    missed = t("timer.missed", "fr", name="pâtes")
    assert harness.synthesizer.spoken[:3] == [
        ("Il est dix heures.", "fr"),
        ("Bonne journée.", "fr"),
        (missed, "fr"),
    ]
    assert harness.synthesizer.spoken.count((missed, "fr")) == 1  # said once


# --- Follow-up window (M1-09) -------------------------------------------------------------------

VOICE = AudioSettings(
    host_api="wasapi", mode="voice", min_utterance_s=0.0, pre_roll_s=0.0, follow_up_s=1.0
)


async def say(harness: Harness, *, tap: bool) -> None:
    """0.5 s of speech then 0.7 s of silence at 48 kHz, 4 channels; a tap first if `tap`."""
    await asyncio.sleep(0)
    if tap:
        harness.keys.press()
        harness.keys.release()
        await asyncio.sleep(0)
    for _ in range(25):
        harness.input.feed(np.full((960, 4), 0.2, np.float32))
    for _ in range(35):
        harness.input.feed(np.zeros((960, 4), np.float32))
    await asyncio.sleep(0)


async def answered(harness: Harness, llm: FakeLLM, count: int) -> None:
    """Play until the model was asked `count` times and the answer finished."""
    for _ in range(1000):
        await harness.play(1, sleep=0.002)
        if len(llm.requests) >= count and harness.printed.count("first audio") >= count:
            await harness.play(2, sleep=0.002)  # the reply's task completes
            return
    raise AssertionError("Jarvis did not answer")


async def test_after_an_answer_a_question_needs_no_tap_within_the_window() -> None:
    llm = FakeLLM("Il est dix heures.")
    harness = Harness(llm=llm, settings=VOICE, detector=FakeVoiceActivityDetector())
    await say(harness, tap=True)
    await answered(harness, llm, 1)
    assert "(follow-up: listening for 1 s)" in harness.printed

    harness.transcriber.text = "Et demain ?"
    await say(harness, tap=False)  # no tap: the window is open
    await answered(harness, llm, 2)
    await harness.quit()

    # The conversation goes on: the follow-up sees the first exchange.
    contents = [message.content for message in llm.requests[1]]
    assert "Quelle heure est-il à Tokyo ?" in contents and "Il est dix heures." in contents
    assert contents[-1] == "Et demain ?"


async def test_the_name_opens_a_question_without_a_tap() -> None:
    llm = FakeLLM("Il est dix heures.")
    wake = FakeWakeWordDetector()
    harness = Harness(llm=llm, settings=VOICE, detector=FakeVoiceActivityDetector(), wake_word=wake)
    await asyncio.sleep(0)
    for _ in range(15):  # 0.3 s of the name: loud enough for the fake detector
        harness.input.feed(np.full((960, 4), 0.9, np.float32))
    await say(harness, tap=False)
    await answered(harness, llm, 1)
    await harness.quit()

    assert "(wake word heard: score 1.0000)" in harness.printed
    assert wake.frames > 0


async def test_the_name_alone_gets_a_yes_then_a_question_needs_no_tap() -> None:
    llm = FakeLLM("Il est dix heures.")
    # The default shortest question (0.3 s): the end of the name after the frame that
    # heard it is not one.
    settings = VOICE.model_copy(update={"min_utterance_s": 0.3})
    harness = Harness(
        llm=llm,
        settings=settings,
        detector=FakeVoiceActivityDetector(),
        wake_word=FakeWakeWordDetector(),
    )
    await asyncio.sleep(0)
    for _ in range(15):  # 0.3 s of the name
        harness.input.feed(np.full((960, 4), 0.9, np.float32))
    for _ in range(75):  # 1.5 s of silence: the name was alone
        harness.input.feed(np.zeros((960, 4), np.float32))
    for _ in range(500):
        await harness.play(1, sleep=0.002)
        if "(listening for" in harness.printed:
            break
    assert harness.synthesizer.spoken == [("Oui ?", "fr")]
    assert "(listening for 1 s)" in harness.printed, harness.printed
    assert llm.requests == []  # the name alone is not a question for the model

    # The window listens: no tap, no name. 0.8 s, as its first 0.3 s are the echo guard.
    for _ in range(40):
        harness.input.feed(np.full((960, 4), 0.2, np.float32))
    for _ in range(35):
        harness.input.feed(np.zeros((960, 4), np.float32))
    await answered(harness, llm, 1)
    await harness.quit()


async def test_a_tap_during_oui_opens_no_window_after_it() -> None:
    llm = FakeLLM("Il est dix heures.")
    settings = VOICE.model_copy(update={"min_utterance_s": 0.3})
    harness = Harness(
        llm=llm,
        settings=settings,
        detector=FakeVoiceActivityDetector(),
        wake_word=FakeWakeWordDetector(),
    )
    await asyncio.sleep(0)
    for _ in range(15):
        harness.input.feed(np.full((960, 4), 0.9, np.float32))
    for _ in range(75):
        harness.input.feed(np.zeros((960, 4), np.float32))
    for _ in range(500):
        await harness.play(1, sleep=0.002)
        if harness.synthesizer.spoken:
            break
    harness.keys.press()  # "Oui ?" is cut: the tap's question, not the window, listens
    harness.keys.release()
    await harness.play(50, sleep=0.002)
    await harness.quit()

    assert harness.synthesizer.spoken == [("Oui ?", "fr")]
    assert "(listening for" not in harness.printed


async def test_after_the_window_speech_is_ignored_until_a_tap() -> None:
    llm = FakeLLM("Il est dix heures.")
    harness = Harness(llm=llm, settings=VOICE, detector=FakeVoiceActivityDetector())
    await say(harness, tap=True)
    await answered(harness, llm, 1)
    for _ in range(60):  # 1.2 s of silence: the window of 1 s closes
        harness.input.feed(np.zeros((960, 4), np.float32))
    await say(harness, tap=False)
    await harness.play(200, sleep=0.002)
    assert len(llm.requests) == 1

    await say(harness, tap=True)
    await answered(harness, llm, 2)
    await harness.quit()


async def test_an_interrupted_answer_opens_no_window() -> None:
    harness = Harness(llm=EndlessLLM(), settings=VOICE, detector=FakeVoiceActivityDetector())
    await say(harness, tap=True)
    await harness.play(20, sleep=0.005)
    harness.keys.press()  # barge-in by the key: a new question, not a follow-up
    harness.keys.release()
    await harness.play(5, sleep=0.005)
    await harness.quit()
    assert "(interrupted)" in harness.printed
    assert "follow-up" not in harness.printed


async def test_push_to_talk_has_no_window() -> None:
    llm = FakeLLM("Il est dix heures.")
    harness = Harness(llm=llm)
    await harness.ask()
    await answered(harness, llm, 1)
    await harness.quit()
    assert "follow-up" not in harness.printed


async def test_a_stop_with_nothing_to_say_opens_no_window() -> None:
    harness = Harness(
        heard="Stop.", tools=True, settings=VOICE, detector=FakeVoiceActivityDetector()
    )
    await say(harness, tap=True)
    await harness.play(100, sleep=0.002)
    await harness.quit()
    assert "(stop)" in harness.printed and "follow-up" not in harness.printed


async def test_nothing_heard_opens_no_window() -> None:
    # The guard against listening in a loop on noise that Whisper hears as nothing.
    harness = Harness(heard="", settings=VOICE, detector=FakeVoiceActivityDetector())
    await say(harness, tap=True)
    await harness.play(100, sleep=0.002)
    await harness.quit()
    assert "(nothing heard)" in harness.printed and "follow-up" not in harness.printed


async def test_a_timer_ending_in_the_window_rings_once_it_closes() -> None:
    llm = timer_call(minutes=0.01)  # 0.6 s
    harness = Harness(llm=llm, tools=True, settings=VOICE, detector=FakeVoiceActivityDetector())
    await say(harness, tap=True)
    await answered(harness, llm, 1)
    assert "(follow-up" in harness.printed
    await harness.play(100, sleep=0.01)  # the timer ends while the window listens
    assert "ringing" not in harness.printed
    for _ in range(60):  # 1.2 s of silence: the window of 1 s closes
        harness.input.feed(np.zeros((960, 4), np.float32))
    for _ in range(300):
        await harness.play(1, sleep=0.005)
        if "ringing" in harness.printed:
            break
    await harness.quit()
    assert "(timer pâtes ringing)" in harness.printed


# --- Barge-in by voice (M1-08) -------------------------------------------------------------------


async def test_speaking_over_jarvis_interrupts_it_and_asks_again() -> None:
    harness = Harness(llm=EndlessLLM(), settings=VOICE, detector=FakeVoiceActivityDetector())
    await say(harness, tap=True)
    for _ in range(200):  # until Jarvis speaks
        await harness.play(1, sleep=0.002)
        if "jarvis:" in harness.printed:
            break
    for _ in range(30):  # 0.6 s of Jarvis speaking, a headset: the microphone hears nothing
        harness.input.feed(np.zeros((960, 4), np.float32))
        await harness.play(1)
    for _ in range(20):  # then 0.4 s of speech over it: no key
        harness.input.feed(np.full((960, 4), 0.2, np.float32))
        await harness.play(1)
    for _ in range(35):  # and the end of the question
        harness.input.feed(np.zeros((960, 4), np.float32))
    for _ in range(200):
        await harness.play(1, sleep=0.002)
        if harness.printed.count("you:") >= 2:
            break
    await harness.quit()

    assert "(interrupted)" in harness.printed
    assert harness.printed.count("you:") == 2  # the speech over Jarvis was a new question


async def test_in_push_to_talk_speech_over_jarvis_does_not_interrupt() -> None:
    harness = Harness(llm=EndlessLLM())
    await harness.ask()
    for _ in range(200):
        await harness.play(1, sleep=0.002)
        if "jarvis:" in harness.printed:
            break
    for _ in range(60):
        harness.input.feed(np.full((960, 4), 0.2, np.float32))
        await harness.play(1)
    await harness.quit()
    assert harness.printed.count("you:") == 1


async def test_jarvis_is_watched_from_its_first_sound_not_while_it_thinks() -> None:
    # The level of Jarvis's voice is learnt from its voice, not from the silence while the
    # model writes the first sentence (review of M1-08).
    from jarvis.satellite.talk import WatchedPlayback

    events: list[str] = []

    class Sink:
        async def play(self, chunks: AsyncIterable[AudioChunk]) -> bool:
            async for _ in chunks:
                events.append("chunk")
            return True

        def stop(self) -> None: ...

    async def slow() -> AsyncIterator[AudioChunk]:
        events.append("thinking")
        await asyncio.sleep(0)
        yield AudioChunk(np.zeros(10, np.float32), 24_000)

    playback = WatchedPlayback(Sink())
    playback.on_speaking = lambda on: events.append(f"speaking {on}")
    assert await playback.play(slow())
    assert events == ["thinking", "speaking True", "chunk", "speaking False"]

    events.clear()

    async def nothing() -> AsyncIterator[AudioChunk]:
        return
        yield

    await playback.play(nothing())
    assert events == []  # nothing played, nothing watched

    class Broken(Sink):
        async def play(self, chunks: AsyncIterable[AudioChunk]) -> bool:
            async for _ in chunks:
                raise RuntimeError("sound card gone")
            return True

    broken = WatchedPlayback(Broken())
    broken.on_speaking = lambda on: events.append(f"speaking {on}")
    with pytest.raises(RuntimeError):
        await broken.play(slow())
    assert events == ["thinking", "speaking True", "speaking False"]  # the watch ends anyway


def spy_on_plays(monkeypatch: pytest.MonkeyPatch) -> list[list[AudioChunk]]:
    """The chunks of each `play()` on the watched speaker, one list per call."""
    from jarvis.satellite.talk import WatchedPlayback

    plays: list[list[AudioChunk]] = []
    original = WatchedPlayback.play

    async def spy(self: WatchedPlayback, chunks: AsyncIterable[AudioChunk]) -> bool:
        seen: list[AudioChunk] = []
        plays.append(seen)

        async def tap() -> AsyncIterator[AudioChunk]:
            async for chunk in chunks:
                seen.append(chunk)
                yield chunk

        return await original(self, tap())

    monkeypatch.setattr(WatchedPlayback, "play", spy)
    return plays


def chimes(plays: list[list[AudioChunk]]) -> list[list[AudioChunk]]:
    from jarvis.satellite.chime import chime

    bell = chime().samples
    return [p for p in plays if p and np.array_equal(p[0].samples, bell)]


async def test_a_ring_s_chime_and_words_are_played_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    # Barge-in learns Jarvis's level from its first sound: from its words, not from the
    # chime, which Silero does not hear as speech (review of M1-08).
    plays = spy_on_plays(monkeypatch)
    harness = Harness(llm=timer_call(), heard="Mets un minuteur pour les pâtes.", tools=True)
    await harness.ask()
    await harness.play(350, sleep=0.005)
    await harness.quit()

    rang = chimes(plays)
    assert len(rang) >= 2
    assert all(len(p) == 1 for p in rang)  # the chime alone
    assert len([p for p in plays if p]) - len(rang) >= 3  # the confirmation, each ring's words


async def test_without_speech_synthesis_a_timer_still_chimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plays = spy_on_plays(monkeypatch)
    harness = Harness(llm=timer_call(), heard="Mets un minuteur pour les pâtes.", tools=True)
    await harness.ask()
    await harness.play(100)  # the confirmation is spoken
    harness.synthesizer.available = False
    await harness.play(350, sleep=0.005)
    await harness.quit()

    assert len(chimes(plays)) >= 2
    assert harness.printed.count("(timer pâtes ringing)") >= 2


async def test_a_tap_while_the_ring_is_synthesized_silences_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Gated(RecordingSynthesizer):
        """Holds the ring's words until the gate opens."""

        def __init__(self) -> None:
            super().__init__()
            self.gate, self.waiting = asyncio.Event(), False

        async def synthesize(
            self, text: str, lang: str, voice: str | None = None
        ) -> AsyncIterator[AudioChunk]:
            if "terminé" in text:
                self.waiting = True
                await self.gate.wait()
            async for chunk in super().synthesize(text, lang, voice):
                yield chunk

    plays = spy_on_plays(monkeypatch)
    synthesizer = Gated()
    harness = Harness(
        llm=timer_call(), synthesizer=synthesizer, heard="Mets un minuteur.", tools=True
    )
    await harness.ask()
    for _ in range(300):
        await harness.play(1, sleep=0.005)
        if synthesizer.waiting:
            break
    assert synthesizer.waiting
    harness.keys.press()  # the person starts a question while the ring is being prepared
    await harness.play(5, sleep=0.005)
    synthesizer.gate.set()
    await harness.play(30, sleep=0.005)
    assert chimes(plays) == []  # neither the chime nor the words over the question
    harness.keys.release()
    await harness.quit()


# --- Unsure transcripts (M1-14) ------------------------------------------------------------


async def test_an_unsure_transcript_is_not_answered_jarvis_asks_again(tmp_path: Path) -> None:
    # Ben's session (2026-12-10): the name alone came back as "J'en revisse. La terre qui
    # est pour eux." and was answered. Kokoro's name alone scored 0.50 to 0.56.
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(
        heard="J'en revisse. La terre qui est pour eux.",
        confidence=0.5,
        min_confidence=0.6,
        turn_log=turns,
    )
    await harness.ask()
    await harness.play(60)
    await harness.quit()

    assert harness.llm.requests == []
    assert harness.synthesizer.spoken == [(t("stt.unsure", "fr"), "fr")]
    assert "you: J'en revisse. La terre qui est pour eux." in harness.printed
    assert "(unsure: confidence 0.50)" in harness.printed
    (record,) = logged(turns.path)
    assert record["kind"] == "unsure" and record["stt_confidence"] == 0.5
    assert record["answer"] == t("stt.unsure", "fr")


async def test_a_sure_transcript_is_answered_and_its_confidence_logged(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(confidence=0.61, min_confidence=0.6, turn_log=turns)
    await harness.ask()
    await harness.play(300)
    await harness.quit()

    assert len(harness.llm.requests) == 1
    (record,) = logged(turns.path)
    assert record["kind"] == "answer" and record["stt_confidence"] == 0.61


async def test_stop_is_obeyed_even_when_unsure() -> None:
    # Stopping is always safe; the Windows voice's "Jarvis, stop." came back as "Stop." at 0.55.
    harness = Harness(heard="Stop.", tools=True, confidence=0.3, min_confidence=0.6)
    await harness.ask()
    await harness.play(30)
    await harness.quit()
    assert "(stop)" in harness.printed and "unsure" not in harness.printed
    assert harness.synthesizer.spoken == []


@pytest.mark.parametrize(
    "made_up", ["Sous-titrage Société Radio-Canada", "Merci d'avoir regardé cette vidéo !"]
)
async def test_a_phrase_whisper_makes_up_is_taken_as_silence(made_up: str) -> None:
    harness = Harness(heard=made_up)  # Whisper is sure of these
    await harness.ask()
    await harness.play(50)
    await harness.quit()

    assert harness.llm.requests == [] and harness.synthesizer.spoken == []
    assert "(nothing heard: a phrase Whisper makes up" in harness.printed


async def pardoned(harness: Harness, count: int) -> None:
    """Play until Jarvis asked again `count` times and finished saying it."""
    for _ in range(1000):
        await harness.play(1, sleep=0.002)
        unsure = harness.printed.count("(unsure:")
        if unsure >= count and len(harness.synthesizer.spoken) >= count:
            await harness.play(100, sleep=0.002)  # it finishes speaking, the task completes
            return
    raise AssertionError("Jarvis did not ask again")


def unsure_voice() -> Harness:
    return Harness(
        heard="J'ai revu.", confidence=0.5, min_confidence=0.6,
        settings=VOICE, detector=FakeVoiceActivityDetector(),
    )  # fmt: skip


WINDOW = "(follow-up: listening for 1 s)"


async def test_after_asking_again_jarvis_listens_but_only_once_in_a_row() -> None:
    # In a noisy room Whisper may make text up each time listening reopens (review of M1-14).
    harness = unsure_voice()
    await say(harness, tap=True)
    await pardoned(harness, 1)
    assert harness.printed.count(WINDOW) == 1

    await say(harness, tap=False)  # the window is open: heard again, unsure again
    await pardoned(harness, 2)
    assert harness.printed.count(WINDOW) == 1  # not reopened

    await say(harness, tap=True)  # the person starts again: a fresh start
    await pardoned(harness, 3)
    await harness.quit()
    assert harness.llm.requests == []
    assert harness.printed.count(WINDOW) == 2


async def test_a_window_left_unused_does_not_count_against_the_next_pardon() -> None:
    harness = unsure_voice()
    await say(harness, tap=True)
    await pardoned(harness, 1)
    for _ in range(60):  # 1.2 s of silence: the window closes unused
        harness.input.feed(np.zeros((960, 4), np.float32))
    await harness.play(50, sleep=0.002)

    await say(harness, tap=True)
    await pardoned(harness, 2)
    await harness.quit()
    assert harness.printed.count(WINDOW) == 2


async def test_a_failed_turn_in_the_window_does_not_count_against_the_next_pardon() -> None:
    harness = unsure_voice()
    await say(harness, tap=True)
    await pardoned(harness, 1)
    harness.transcriber.available = False
    await say(harness, tap=False)  # in the window, but speech-to-text fails
    for _ in range(100):
        await harness.play(1, sleep=0.002)
        if "speech-to-text failed" in harness.printed:
            break
    await harness.play(50, sleep=0.002)
    harness.transcriber.available = True

    await say(harness, tap=True)  # a fresh tap
    await pardoned(harness, 2)
    await harness.quit()
    assert harness.printed.count(WINDOW) == 2


async def test_an_interrupted_pardon_opens_no_window_and_counts_for_nothing() -> None:
    harness = unsure_voice()
    await say(harness, tap=True)
    for _ in range(1000):
        await harness.play(1, sleep=0.002)
        if harness.synthesizer.spoken:
            break
    assert WINDOW not in harness.printed  # still speaking: the tap below interrupts it
    await say(harness, tap=True)  # the person cuts in to repeat, and is unsure again
    await pardoned(harness, 2)
    await harness.quit()
    assert harness.printed.count(WINDOW) == 1  # opened by the second "Pardon" only


async def test_a_made_up_phrase_after_the_name_is_silence_too() -> None:
    harness = Harness(heard="Jarvis. Sous-titrage Société Radio-Canada.")
    await harness.ask()
    await harness.play(50)
    await harness.quit()
    assert harness.llm.requests == [] and harness.synthesizer.spoken == []


async def test_the_trial_note_is_obeyed_even_when_unsure(tmp_path: Path) -> None:
    turns, trials = TurnLog(tmp_path / "turns.jsonl"), TrialLog(tmp_path / "trial-log.md")
    harness = Harness(turn_log=turns, trial_log=trials, min_confidence=0.6)
    await harness.ask()
    await harness.play(100)
    harness.transcriber.text = "Jarvis, note que ça n'a pas marché."
    harness.transcriber.confidence = 0.4
    await harness.ask()
    await harness.play(30)
    await harness.quit()
    assert [record["kind"] for record in logged(turns.path)] == ["answer", "trial"]


async def test_a_fast_intent_is_logged(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(
        llm=FakeLLM(), heard="Mets un minuteur de dix minutes pour les pâtes.", tools=True,
        turn_log=turns,
    )  # fmt: skip
    await harness.ask()
    await harness.play(100)
    await harness.quit()
    (record,) = logged(turns.path)
    assert record["fast_intent"] == "timer.start"
    assert record["answer"] == "C'est parti pour 10 minutes, minuteur pâtes."


# Who speaks (M3-04)

MEMBER_A = Identity(Outcome.RECOGNISED, "prf_a", "adult", 0.82)
MEMBER_B = Identity(Outcome.RECOGNISED, "prf_b", "child", 0.79)
STRANGER = Identity(Outcome.UNKNOWN, None, "guest", 0.31)
NOBODY = Identity(Outcome.NOBODY_ENROLLED, None, None, 0.0)
NO_WINDOW = AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0, follow_up_s=0)


def speakers(*voices: Identity, delay: float = 0.0) -> Any:
    """The identities of the next turns, in order: fake voices."""
    queue = list(voices)

    async def identify(audio: AudioChunk) -> Identity:
        assert audio.samples.size > 0  # the turn's own audio, in memory
        await asyncio.sleep(delay)
        return queue.pop(0)

    return identify


async def turns_of(harness: Harness, count: int) -> list[int]:
    """Ask `count` questions; how many questions each request to the model held."""
    for _ in range(count):
        await harness.ask()
        await harness.play(100)
    await harness.quit()
    requests = harness.llm.requests
    return [sum(m.role == "user" for m in request) for request in requests]


async def test_a_recognised_member_is_logged_by_id_and_confidence(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(turn_log=turns, identify=speakers(MEMBER_A, delay=0.05))
    await harness.ask()
    await harness.play(100, sleep=0.002)  # the answer waits for the voice
    await harness.quit()
    (answer,) = logged(turns.path)
    assert (answer["profile_id"], answer["speaker_confidence"]) == ("prf_a", 0.82)
    assert answer["speaker_wait_ms"] > 0  # measured on its own line
    assert f"speaker wait {answer['speaker_wait_ms']:.0f} ms" in harness.printed


async def test_stop_never_waits_for_the_speaker(tmp_path: Path) -> None:
    never = asyncio.Event()

    async def identify(audio: AudioChunk) -> Identity:
        await never.wait()
        return MEMBER_A

    turns = TurnLog(tmp_path / "turns.jsonl")
    harness = Harness(heard="Stop.", turn_log=turns, identify=identify)
    await harness.ask()
    await harness.play(30)
    await harness.quit()
    (stop,) = logged(turns.path)
    assert stop["kind"] == "stop" and stop["speaker_wait_ms"] is None


async def test_outside_the_follow_up_window_each_member_gets_their_own_history() -> None:
    harness = Harness(settings=NO_WINDOW, identify=speakers(MEMBER_A, MEMBER_B, MEMBER_A))
    assert await turns_of(harness, 3) == [1, 1, 2]


async def test_inside_the_follow_up_window_the_next_voice_gets_the_exchange_heard() -> None:
    harness = Harness(identify=speakers(MEMBER_A, MEMBER_B))  # follow_up_s: 8 s
    assert await turns_of(harness, 2) == [1, 2]


async def test_a_stranger_gets_no_history_and_leaves_none() -> None:
    voices = speakers(MEMBER_A, STRANGER, STRANGER, MEMBER_A)
    harness = Harness(settings=NO_WINDOW, identify=voices)
    assert await turns_of(harness, 4) == [1, 1, 1, 2]


async def test_before_anyone_enrols_the_household_shares_its_history() -> None:
    harness = Harness(settings=NO_WINDOW, identify=speakers(NOBODY, NOBODY))
    assert await turns_of(harness, 2) == [1, 2]


async def test_in_voice_mode_the_next_voice_in_the_window_gets_the_exchange_heard() -> None:
    # The window opens when the answer ends: a question heard in it is a follow-up,
    # whatever silence ended it (review of PR #75: the silence was taken for speech).
    llm = FakeLLM("Il est dix heures.")
    voices = speakers(MEMBER_A, MEMBER_B)
    detector = FakeVoiceActivityDetector()
    harness = Harness(llm=llm, settings=VOICE, detector=detector, identify=voices)
    await say(harness, tap=True)
    await answered(harness, llm, 1)
    harness.transcriber.text = "Et demain ?"
    await say(harness, tap=False)  # in the window
    await answered(harness, llm, 2)
    await harness.quit()
    assert [sum(m.role == "user" for m in request) for request in llm.requests] == [1, 2]


async def test_after_a_pardon_the_next_voice_does_not_get_the_exchange_before_it() -> None:
    # "Pardon ?" was heard to the end, but it is not an exchange to follow up.
    voices = speakers(MEMBER_A, MEMBER_B, MEMBER_B)
    harness = Harness(identify=voices, min_confidence=0.5)
    await harness.ask()
    await harness.play(100)
    harness.transcriber.confidence = 0.2
    await harness.ask()
    await harness.play(100)
    assert "(unsure: confidence 0.20)" in harness.printed
    harness.transcriber.confidence = 1.0
    await harness.ask()
    await harness.play(100)
    await harness.quit()
    requests = harness.llm.requests
    assert [sum(m.role == "user" for m in request) for request in requests] == [1, 1]


async def test_a_turn_cut_while_the_voice_is_worked_out_cancels_it() -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def identify(audio: AudioChunk) -> Identity:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return MEMBER_A

    harness = Harness(identify=identify)
    await harness.ask()
    await asyncio.wait_for(started.wait(), 1)
    harness.keys.press()  # barge-in: the turn is cut before anyone is known
    await asyncio.wait_for(cancelled.wait(), 1)
    harness.keys.release()
    await harness.quit()
    assert not harness.llm.requests  # nothing was asked without knowing who spoke


async def test_a_turn_too_short_to_identify_logs_no_score(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    short = Identity(Outcome.TOO_SHORT, None, "guest", 0.0)
    harness = Harness(turn_log=turns, identify=speakers(short))
    await harness.ask()
    await harness.play(100)
    await harness.quit()
    (answer,) = logged(turns.path)
    assert answer["profile_id"] is None and answer["speaker_confidence"] is None


async def test_after_a_failed_answer_the_next_voice_gets_nothing_older() -> None:
    # The apology was heard to the end, but the exchange before it (another member's,
    # maybe minutes ago) is not what the room has just heard (review of PR #77).
    llm = FakeLLM("Il est dix heures.")
    harness = Harness(llm=llm, identify=speakers(MEMBER_A, MEMBER_B, MEMBER_B))
    await harness.ask()
    await harness.play(100)
    llm.available = False
    await harness.ask()
    await harness.play(100)
    llm.available = True
    await harness.ask()  # within the follow-up window of the apology
    await harness.play(100)
    await harness.quit()
    assert [sum(m.role == "user" for m in request) for request in llm.requests] == [1, 1]


# "Qui me parle ?" (M3-04, PR 6)


def voice(index: int) -> np.ndarray:
    """A fake voice's embedding: one axis each, so two voices never match."""
    vector = np.zeros(192, np.float32)
    vector[index] = 1.0
    return vector


REQUESTER = Identity(Outcome.UNKNOWN, None, "guest", 0.4, vector=voice(0), speech_s=2.5)
SAME = Identity(Outcome.RECOGNISED, "prf_a", "adult", 0.8, vector=voice(0), speech_s=2.0)
OTHER = Identity(Outcome.RECOGNISED, "prf_b", "adult", 0.8, vector=voice(1), speech_s=2.0)
CLOSE_TWO = Identity(Outcome.CLOSE, None, "adult", 0.8, vector=voice(0), speech_s=2.0)
BRIEF = Identity(Outcome.RECOGNISED, "prf_a", "adult", 0.8, vector=voice(0), speech_s=1.2)
TOO_SHORT_ASK = Identity(Outcome.TOO_SHORT, None, "guest", 0.0, speech_s=0.6)
# A request close to two members (a "guest" member: denied, so asked), then a third
# member whose voice passes against the request's, but who is not one of the two.
CLOSE_ASK = Identity(
    Outcome.CLOSE, None, "guest", 0.8, vector=voice(0), speech_s=2.0, close=("prf_a", "prf_c")
)
SIBLING = Identity(Outcome.RECOGNISED, "prf_b", "adult", 0.8, vector=voice(0), speech_s=2.0)
NAMES = {"prf_a": "Camille", "prf_b": "Alpha", "prf_c": "Beta"}
REMEMBER = "Retiens que le chien a peur de l'orage."
ANSWER = "C'est Camille qui parle."
NOTED = "C'est noté : le chien a peur de l'orage."


async def asked_then_answered(
    *voices: Identity,
    answers: Sequence[str] = (ANSWER,),
    settings: AudioSettings = SETTINGS,
    wait: float = 0.0,
    turn_log: TurnLog | None = None,
) -> tuple[Harness, FactStore]:
    """A request denied to a voice not identified, then `answers`, one turn each."""
    memory = FactStore(":memory:")
    harness = Harness(
        llm=FakeLLM("le chien a peur de l'orage"),
        heard=REMEMBER,
        tools=True,
        memory=memory,
        identify=speakers(*voices),
        names=lambda: NAMES,
        settings=settings,
        turn_log=turn_log,
    )
    await harness.ask()
    await harness.play(300)
    for answer in answers:
        await asyncio.sleep(wait)
        harness.transcriber.text = answer
        await harness.ask()
        await harness.play(300)
    await harness.quit()
    return harness, memory


def said(harness: Harness) -> str:
    """Everything Jarvis said, its sentences joined."""
    return " ".join(text for text, _ in harness.synthesizer.spoken)


WHO, WHO_AGAIN = t("speaker.who", "fr"), t("speaker.who_again", "fr")
NOT_RECOGNISED = t("speaker.not_recognised", "fr")


async def test_the_requester_s_voice_answering_who_is_speaking_runs_the_request() -> None:
    harness, memory = await asked_then_answered(REQUESTER, SAME)
    assert said(harness).startswith(WHO) and said(harness).endswith(NOTED)
    assert [fact.text for fact in memory.all()] == ["le chien a peur de l'orage"]


async def test_another_member_giving_the_requester_s_name_is_refused(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    harness, memory = await asked_then_answered(REQUESTER, OTHER, turn_log=turns)
    assert said(harness) == f"{WHO} {NOT_RECOGNISED}" and memory.all() == []
    # The answer says a name: it is the speaker's turn, which their erasure reaches.
    assert [turn.kind for turn in turns.of_person("prf_b")] == ["who"]


async def test_another_member_giving_their_own_name_is_refused() -> None:
    harness, memory = await asked_then_answered(
        REQUESTER, OTHER, answers=["C'est Alpha qui parle."]
    )
    assert said(harness) == f"{WHO} {NOT_RECOGNISED}" and memory.all() == []


async def test_close_voices_answering_are_refused() -> None:
    harness, memory = await asked_then_answered(REQUESTER, CLOSE_TWO)
    assert said(harness).endswith(NOT_RECOGNISED) and memory.all() == []


async def test_a_request_close_to_two_members_is_answered_by_one_of_them_only() -> None:
    harness, memory = await asked_then_answered(
        CLOSE_ASK, SIBLING, answers=["C'est Alpha qui parle."]
    )
    assert said(harness).endswith(NOT_RECOGNISED) and memory.all() == []
    harness, memory = await asked_then_answered(CLOSE_ASK, SAME)
    assert [fact.text for fact in memory.all()] == ["le chien a peur de l'orage"]


async def test_a_short_answer_is_asked_again_once() -> None:
    harness, memory = await asked_then_answered(REQUESTER, BRIEF, SAME, answers=[ANSWER] * 2)
    assert said(harness).startswith(f"{WHO} {WHO_AGAIN}")
    assert [fact.text for fact in memory.all()] == ["le chien a peur de l'orage"]


async def test_two_short_answers_are_refused() -> None:
    harness, memory = await asked_then_answered(REQUESTER, BRIEF, BRIEF, answers=[ANSWER] * 2)
    assert said(harness).endswith(NOT_RECOGNISED) and memory.all() == []


async def test_after_a_request_too_short_to_embed_the_named_voice_decides() -> None:
    # Nothing to compare the answer with: the member named, recognised, is taken.
    _harness, memory = await asked_then_answered(TOO_SHORT_ASK, SAME)
    assert [fact.text for fact in memory.all()] == ["le chien a peur de l'orage"]


async def test_an_answer_naming_nobody_is_a_request_of_its_own() -> None:
    # "Quel temps demain ?" from someone else is not taken as the answer: the request
    # waiting is dropped, not run as theirs.
    harness, memory = await asked_then_answered(
        REQUESTER, SAME, answers=["Raconte-moi une blague."]
    )
    assert memory.all() == [] and NOT_RECOGNISED not in said(harness)
    assert harness.llm.requests[-1][-1].content.endswith("Raconte-moi une blague.")


async def test_without_a_window_to_answer_in_nothing_is_asked() -> None:
    harness, _memory = await asked_then_answered(REQUESTER, answers=[], settings=NO_WINDOW)
    assert WHO not in said(harness) and t("tool.denied", "fr") in said(harness)


async def test_an_answer_after_the_window_closed_is_a_request_of_its_own() -> None:
    short_window = SETTINGS.model_copy(update={"follow_up_s": 0.05})
    harness, memory = await asked_then_answered(REQUESTER, SAME, settings=short_window, wait=0.2)
    assert said(harness).startswith(WHO) and memory.all() == []


@pytest.mark.parametrize(("cosine", "runs"), [(0.6, True), (0.4, False)])
async def test_the_answer_is_compared_with_the_request_at_the_enrolment_threshold(
    cosine: float, runs: bool
) -> None:
    # One turn against another, as enrolment compares samples: 0.5, not the 0.65 a turn
    # needs against a profile's voiceprints.
    vector = (cosine * voice(0) + math.sqrt(1 - cosine**2) * voice(1)).astype(np.float32)
    answer = Identity(Outcome.RECOGNISED, "prf_a", "adult", 0.8, vector=vector, speech_s=2.0)
    _harness, memory = await asked_then_answered(REQUESTER, answer)
    assert bool(memory.all()) is runs


async def test_a_name_said_stays_in_the_turn_s_text_and_goes_with_its_erasure(
    tmp_path: Path,
) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    await asked_then_answered(REQUESTER, SAME, turn_log=turns)
    asked, who, ran = logged(turns.path)
    assert (asked["profile_id"], who["profile_id"], ran["profile_id"]) == (None, "prf_a", "prf_a")
    assert (who["kind"], who["question"], who["speaker_confidence"]) == ("who", ANSWER, 0.8)
    for line in (asked, who, ran):  # a name only in what was heard or said
        fields = {k: v for k, v in line.items() if k not in ("question", "answer")}
        assert "Camille" not in json.dumps(fields)
    assert turns.erase_person("prf_a") == 2
    assert ANSWER not in turns.path.read_text(encoding="utf-8")
    assert [turn.profile_id for turn in turns.of_person("prf_a")] == []
