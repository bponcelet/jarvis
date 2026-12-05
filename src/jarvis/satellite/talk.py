"""`jarvis talk`: hold the key, ask, release, hear the answer (ticket P-04).

The first voice loop of the prototype: push-to-talk, incremental transcription
(ADR 0009), the LLM streamed sentence by sentence into speech synthesis, and the
speaker. Each sentence plays as soon as it is synthesized while the model writes the
next ones. Pressing the key while Jarvis speaks stops the answer at once (barge-in):
playback, synthesis and generation.

Each turn prints its timings from the key release: transcript, first token, first
sentence and first audio (target: first audio under 1.8 s). The text of both sides is
shown to the operator only, never logged. Audio stays in memory (AGENTS rule 4).
"""

from __future__ import annotations

import asyncio
import contextlib
import statistics
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TextIO

from jarvis.satellite import streams
from jarvis.satellite.capture import Microphone, PushToTalk, Recording, utterances
from jarvis.satellite.devices import DeviceTable, select_device
from jarvis.satellite.keys import KeyListener
from jarvis.satellite.listen import LiveTranscription, _line_width
from jarvis.satellite.playback import Speaker
from jarvis.shared.config import AudioSettings
from jarvis.shared.engines import (
    AudioChunk,
    ChatMessage,
    EngineUnavailableError,
    LLMClient,
    Synthesizer,
    Transcriber,
    TranscriptionSession,
)
from jarvis.shared.i18n import t
from jarvis.shared.sentences import sentences

TARGET_FIRST_AUDIO_MS = 1800
HISTORY_TURNS = 4  # previous exchanges sent back to the model


@dataclass
class TurnTimings:
    """Milliseconds from the key release; None when the stage was not reached."""

    transcript: float
    first_token: float | None = None
    first_sentence: float | None = None
    first_audio: float | None = None
    interrupted: bool = False

    def line(self) -> str:
        def ms(value: float | None) -> str:
            return f"{value:.0f} ms" if value is not None else "-"

        stopped = " (interrupted)" if self.interrupted else ""
        return (
            f"transcript {ms(self.transcript)} | first token {ms(self.first_token)} | "
            f"first sentence {ms(self.first_sentence)} | first audio {ms(self.first_audio)}"
            f"{stopped}"
        )


@dataclass
class Conversation:
    """The system prompt and the last exchanges, kept in memory for this run only."""

    system: str
    turns: list[tuple[str, str]] = field(default_factory=list)

    def messages(self, question: str) -> list[ChatMessage]:
        history = [
            message
            for asked, answered in self.turns[-HISTORY_TURNS:]
            for message in (
                ChatMessage(role="user", content=asked),
                ChatMessage(role="assistant", content=answered),
            )
        ]
        return [
            ChatMessage(role="system", content=self.system),
            *history,
            ChatMessage(role="user", content=question),
        ]

    def add(self, question: str, answer: str) -> None:
        if answer:
            self.turns.append((question, answer))


class Talk:
    """One conversation: answers each recording, stops speaking when the key is pressed."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        synthesizer: Synthesizer,
        speaker: Speaker,
        conversation: Conversation,
        out: TextIO,
    ) -> None:
        self._llm = llm
        self._synthesizer = synthesizer
        self._speaker = speaker
        self._conversation = conversation
        self._out = out
        self._reply: asyncio.Task[TurnTimings | None] | None = None
        self.timings: list[TurnTimings] = []

    def interrupt(self) -> None:
        """Barge-in: stop the answer in progress (playback, synthesis, generation)."""
        if self._reply is not None and not self._reply.done():
            self._speaker.stop()
            self._reply.cancel()

    def answer(self, recording: Recording, session: TranscriptionSession) -> None:
        self.interrupt()
        self._reply = asyncio.ensure_future(self._answer(recording, session))
        self._reply.add_done_callback(self._record)

    async def wait(self) -> None:
        if self._reply is not None:
            await asyncio.gather(self._reply, return_exceptions=True)

    def _record(self, task: asyncio.Task[TurnTimings | None]) -> None:
        if not task.cancelled() and task.exception() is None and (timing := task.result()):
            self.timings.append(timing)

    async def _answer(
        self, recording: Recording, session: TranscriptionSession
    ) -> TurnTimings | None:
        released = recording.ended_monotonic

        def since_release() -> float:
            return (time.perf_counter() - released) * 1000

        try:
            transcript = await session.finish()
        except EngineUnavailableError as exc:
            self._print(f"jarvis: speech-to-text failed: {exc}")
            return None
        timings = TurnTimings(transcript=since_release())
        if not transcript.text:
            self._print("(nothing heard)")
            return None
        question, lang = transcript.text, transcript.lang
        self._print(f"you: {question}")
        answer: list[str] = []

        async def text() -> AsyncIterator[str]:
            stream = self._llm.stream_chat(self._conversation.messages(question))
            async with _closing(stream):
                async for delta in stream:
                    if delta.text:
                        if timings.first_token is None:
                            timings.first_token = since_release()
                        answer.append(delta.text)
                        yield delta.text

        async def speech() -> AsyncIterator[AudioChunk]:
            async with _closing(sentences(text())) as spoken:
                async for sentence in spoken:
                    if timings.first_sentence is None:
                        timings.first_sentence = since_release()
                    self._print(
                        f"{'jarvis:' if timings.first_audio is None else '       '} {sentence}"
                    )
                    audio = self._synthesizer.synthesize(sentence, lang)
                    async with _closing(audio):
                        async for chunk in audio:
                            if timings.first_audio is None:
                                timings.first_audio = since_release()
                            yield chunk

        try:
            timings.interrupted = not await self._speaker.play(speech())
        except asyncio.CancelledError:
            timings.interrupted = True
            self._print(timings.line())
            raise
        except EngineUnavailableError as exc:
            self._print(f"jarvis: {exc}")
            await self._apologize(lang)
        finally:
            self._conversation.add(question, "".join(answer).strip())
        self._print(timings.line())
        return timings

    async def _apologize(self, lang: str) -> None:
        with contextlib.suppress(EngineUnavailableError):
            await self._speaker.play(
                self._synthesizer.synthesize(t("error.engine_unavailable", lang), lang)
            )

    def _print(self, line: str) -> None:
        print(line, file=self._out, flush=True)


async def run_talk(
    settings: AudioSettings,
    table: DeviceTable,
    *,
    keys: KeyListener,
    transcriber: Transcriber,
    llm: LLMClient,
    synthesizer: Synthesizer,
    languages: Sequence[str],
    assistant_name: str,
    open_input: streams.InputOpener = streams.open_input,
    open_output: streams.OutputOpener = streams.open_output,
    out: TextIO = sys.stdout,
    warm_up: bool = True,
) -> list[TurnTimings]:
    """Run until cancelled (Ctrl+C), then print the latency summary.

    `warm_up`: ask the model for one token first, so that the first question does not
    wait for the model to load (15 s with Ollama) and finds the system prompt cached.
    """
    input_device = select_device(table, settings.input_device, "input", host_api=settings.host_api)
    output_device = select_device(
        table, settings.output_device, "output", host_api=settings.host_api
    )
    print(f"Microphone: {input_device.label()} ({input_device.host_api})", file=out)
    print(f"Speaker:    {output_device.label()} ({output_device.host_api})", file=out)
    print(
        f"Hold {settings.push_to_talk_key}, ask, release to hear the answer; press again to "
        "interrupt. Ctrl+C to quit.",
        file=out,
        flush=True,
    )

    def show_partial(text: str) -> None:
        width = _line_width()
        shown = text if len(text) <= width else "..." + text[-(width - 3) :]
        out.write("\r" + shown.ljust(width))
        out.flush()

    conversation = Conversation(system=t("prompt.system", languages[0], name=assistant_name))
    if warm_up:
        print("Warming up the language model...", file=out, flush=True)
        await _warm_up(llm, conversation, out)
    with Speaker(output_device, open_output=open_output) as speaker:
        talk = Talk(
            llm=llm, synthesizer=synthesizer, speaker=speaker, conversation=conversation, out=out
        )
        live = LiveTranscription(transcriber, languages, show_partial, on_started=talk.interrupt)
        push_to_talk = PushToTalk(
            min_utterance_s=settings.min_utterance_s,
            max_utterance_s=settings.max_utterance_s,
            pre_roll_s=settings.pre_roll_s,
            clock=time.perf_counter,
            live=live,
        )
        try:
            microphone = Microphone(input_device, open_input=open_input)
            async for recording in utterances(microphone, keys, push_to_talk):
                if live.shown:
                    out.write("\r" + " " * _line_width() + "\r")
                    live.shown = ""
                session = live.take()
                if session is None:  # not expected: PushToTalk always starts one first
                    session = transcriber.open_session(languages)
                    session.feed(recording.audio)
                talk.answer(recording, session)
        finally:
            talk.interrupt()
            await talk.wait()
            await live.close()
            print(summarize(talk.timings), file=out, flush=True)
    return talk.timings


async def _warm_up(llm: LLMClient, conversation: Conversation, out: TextIO) -> None:
    started = time.perf_counter()
    try:
        stream = llm.stream_chat(conversation.messages("."), max_tokens=1)
        async with _closing(stream):
            async for _ in stream:
                pass
    except EngineUnavailableError as exc:
        print(f"jarvis: {exc}", file=out, flush=True)  # each answer will apologize
        return
    print(f"Language model ready in {time.perf_counter() - started:.1f} s.", file=out, flush=True)


@asynccontextmanager
async def _closing[T](stream: AsyncIterator[T]) -> AsyncIterator[AsyncIterator[T]]:
    """Close an async stream when leaving the block, even early: stops what feeds it."""
    try:
        yield stream
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()


def summarize(timings: Sequence[TurnTimings]) -> str:
    """Median time to first audio over answers that played (target from ticket P-04)."""
    heard = [t.first_audio for t in timings if t.first_audio is not None and not t.interrupted]
    if not heard:
        return "No answer played."
    median = statistics.median(heard)
    verdict = "met" if median < TARGET_FIRST_AUDIO_MS else "not met"
    return (
        f"{len(heard)} answers: first audio median {median:.0f} ms after release, "
        f"max {max(heard):.0f} ms (target < {TARGET_FIRST_AUDIO_MS} ms: {verdict})."
    )
