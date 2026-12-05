"""`jarvis talk` (ticket P-04): ask by voice, hear the answer sentence by sentence, interrupt.

Fake sound card, key, transcriber, model and synthesizer: no audio device, model or GPU.
"""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator, Sequence
from typing import Any

import numpy as np

from jarvis.backends.fake import FakeLLM, FakeSynthesizer, FakeTranscriber
from jarvis.satellite.talk import TurnTimings, run_talk, summarize
from jarvis.shared.config import AudioSettings
from jarvis.shared.engines import (
    AudioChunk,
    ChatMessage,
    EngineUnavailableError,
    LLMDelta,
    ToolSpec,
)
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


class Harness:
    def __init__(
        self,
        *,
        llm: Any = None,
        synthesizer: Any = None,
        heard: str = "Quelle heure est-il ?",
        warm_up: bool = False,
    ):
        self.input, self.output, self.keys = FakeInput(), FakeOutput(), FakeKeys()
        self.out = io.StringIO()
        self.llm = llm if llm is not None else FakeLLM("Il est dix heures. Bonne journée.")
        self.synthesizer = synthesizer if synthesizer is not None else RecordingSynthesizer()
        self.task = asyncio.ensure_future(
            run_talk(
                SETTINGS,
                device_table(),
                keys=self.keys,
                transcriber=FakeTranscriber(text=heard),
                llm=self.llm,
                synthesizer=self.synthesizer,
                languages=["fr"],
                assistant_name="Jarvis",
                open_input=self.input,
                open_output=self.output,
                out=self.out,
                warm_up=warm_up,
            )
        )
        self.played: list[np.ndarray] = []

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
    assert messages[-1] == ChatMessage(role="user", content="Quelle heure est-il ?")
    audio = np.concatenate(harness.played)
    assert np.count_nonzero(audio > 0.2) > 4_000  # the speaker received the speech
    printed = harness.printed
    assert "you: Quelle heure est-il ?" in printed
    assert "jarvis: Il est dix heures." in printed
    assert "first token" in printed and "first audio" in printed
    assert "1 answers: first audio median" in printed  # summary on quit
    assert harness.keys.stopped and harness.output.stream.closed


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


async def test_an_unavailable_model_at_warm_up_does_not_stop_the_loop() -> None:
    synthesizer = RecordingSynthesizer()
    harness = Harness(llm=FakeLLM(available=False), synthesizer=synthesizer, warm_up=True)
    await asyncio.sleep(0.05)
    assert "unavailable" in harness.printed
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    assert synthesizer.spoken == [(t("error.engine_unavailable", "fr"), "fr")]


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


def test_summary_without_answers() -> None:
    assert summarize([]) == "No answer played."


def test_engine_error_type_is_reexported() -> None:
    assert issubclass(EngineUnavailableError, RuntimeError)
