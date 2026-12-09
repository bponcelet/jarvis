"""`jarvis listen`: hold the push-to-talk key, speak, release, read the transcript.

With `audio.mode: voice`, a tap on the key and the end of the voice replace holding it
(M1-06).

A manual check of speech-to-text before the voice loop exists (ticket P-02), and the
way to measure transcription latency on real speech. Speech is transcribed while the
key is held (ticket P-02b, ADR 0009): the partial text is shown as it comes, and the
time printed runs from the end of speech to the final transcript (target: under 300 ms
for 5 s of French on the RTX 5090). Audio stays in memory and is dropped after
transcription (AGENTS rule 4). The text is shown to the operator only, never logged.
"""

from __future__ import annotations

import asyncio
import collections
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from typing import TextIO

from jarvis.satellite import streams
from jarvis.satellite.capture import Microphone, utterances
from jarvis.satellite.devices import DeviceTable, select_device
from jarvis.satellite.end_of_speech import how_to_speak, make_capture
from jarvis.satellite.keys import KeyListener
from jarvis.shared.config import AudioSettings, WakeWordSettings
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioArray,
    AudioChunk,
    Transcriber,
    TranscriptionSession,
    VoiceActivityDetector,
    WakeWordDetector,
)

TARGET_MS = 300
TARGET_RANGE_S = (4.0, 6.0)  # "a 5 s utterance"


async def run_listen(
    settings: AudioSettings,
    table: DeviceTable,
    *,
    keys: KeyListener,
    transcriber: Transcriber,
    languages: Sequence[str],
    open_input: streams.InputOpener = streams.open_input,
    out: TextIO = sys.stdout,
    detector: VoiceActivityDetector | None = None,
    wake_word: WakeWordDetector | None = None,
    wake_settings: WakeWordSettings | None = None,
) -> None:
    """Run until cancelled (Ctrl+C), then print the latency summary.

    `detector` ends utterances in `audio.mode: voice` (M1-06); `wake_word` opens them
    when the name is heard (M1-07), as a tap does.
    """
    device = select_device(table, settings.input_device, "input", host_api=settings.host_api)
    print(f"Microphone: {device.label()} ({device.host_api})", file=out)
    print(
        how_to_speak(
            settings,
            "then the transcript shows. Ctrl+C to quit.",
            wake_word=wake_word.word if wake_word is not None else None,
        ),
        file=out,
        flush=True,
    )

    def show_partial(text: str) -> None:
        # One line, rewritten in place: it must not wrap, or "\r" stops overwriting it.
        width = _line_width()
        shown = text if len(text) <= width else "..." + text[-(width - 3) :]
        out.write("\r" + shown.ljust(width))
        out.flush()

    live = LiveTranscription(transcriber, languages, show_partial)

    # time.monotonic ticks every ~16 ms on Windows.
    def woken(score: float) -> None:
        print(f"(wake word heard: score {score:.4f})", file=out, flush=True)

    capture = make_capture(
        settings,
        detector,
        clock=time.perf_counter,
        live=live,
        wake_word=wake_word,
        wake=wake_settings,
        on_wake=woken,
    )
    timings: list[tuple[float, float]] = []
    try:
        microphone = Microphone(device, open_input=open_input)
        async for recording in utterances(microphone, keys, capture):
            if live.shown:  # clear the partial line before logs and the final transcript
                out.write("\r" + " " * _line_width() + "\r")
                live.shown = ""
            session = live.take()
            if session is None:  # not expected: the capture always starts one first
                session = transcriber.open_session(languages)
                session.feed(recording.audio)
            transcript = await session.finish()
            # From the end of speech (key released, or silence detected) to the transcript.
            elapsed_ms = (time.perf_counter() - recording.ended_monotonic) * 1000
            timings.append((recording.audio.duration_s, elapsed_ms))
            print(
                f"{recording.audio.duration_s:.1f} s -> {elapsed_ms:.0f} ms after the end of "
                f"speech [{transcript.lang}, confidence {transcript.confidence:.2f}] "
                f"{transcript.text or '(nothing heard)'}",
                file=out,
                flush=True,
            )
    finally:
        await live.close()
        print(summarize(timings), file=out, flush=True)


class LiveTranscription:
    """Feeds the recording to a transcription session while the key is held (`LiveAudio`)."""

    def __init__(
        self,
        transcriber: Transcriber,
        languages: Sequence[str],
        show_partial: Callable[[str], None],
        *,
        on_started: Callable[[], None] | None = None,
        on_abandoned: Callable[[], None] | None = None,
    ) -> None:
        self._transcriber = transcriber
        self._languages = list(languages)
        self._show_partial = show_partial
        self._on_started = on_started  # e.g. stop speaking: the person talks again
        self._on_abandoned = on_abandoned  # no question came after all
        self._session: TranscriptionSession | None = None
        # Sessions of recordings that ended, in order: the next press may start while
        # the previous transcript is still being finished.
        self._ended: collections.deque[TranscriptionSession] = collections.deque()
        self._cancelling: set[asyncio.Future[None]] = set()
        self.shown = ""

    def started(self) -> None:
        if self._on_started is not None:
            self._on_started()
        self._session = self._transcriber.open_session(self._languages)
        self.shown = ""

    def recorded(self, samples: AudioArray) -> None:
        if self._session is None:
            return
        self._session.feed(AudioChunk(samples, CAPTURE_SAMPLE_RATE))
        text = self._session.partial()
        if text and text != self.shown:
            self.shown = text
            self._show_partial(text)

    def ended(self) -> None:
        if self._session is not None:
            self._ended.append(self._session)
            self._session = None

    def abandoned(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            self._cancel(session)
        if self._on_abandoned is not None:
            self._on_abandoned()

    def take(self) -> TranscriptionSession | None:
        """The session of the oldest recording not yet transcribed."""
        return self._ended.popleft() if self._ended else None

    async def close(self) -> None:
        """Cancel every session not finished: their audio is dropped."""
        sessions = [*self._ended, *([self._session] if self._session else [])]
        self._ended.clear()
        self._session = None
        for session in sessions:
            self._cancel(session)
        if self._cancelling:
            await asyncio.gather(*self._cancelling, return_exceptions=True)

    def _cancel(self, session: TranscriptionSession) -> None:
        task = asyncio.ensure_future(session.cancel())
        self._cancelling.add(task)
        task.add_done_callback(self._cancelling.discard)


def _line_width() -> int:
    return max(20, shutil.get_terminal_size().columns - 1)


def summarize(timings: Sequence[tuple[float, float]]) -> str:
    """Median transcription time, overall and for utterances of about 5 s."""
    if not timings:
        return "Transcription: no utterance."
    overall = statistics.median(ms for _, ms in timings)
    low, high = TARGET_RANGE_S
    target = [ms for seconds, ms in timings if low <= seconds <= high]
    line = f"Transcription: median {overall:.0f} ms over {len(timings)} utterances"
    if target:
        median = statistics.median(target)
        verdict = "met" if median < TARGET_MS else "missed"
        line += (
            f"; {low:.0f}-{high:.0f} s utterances: median {median:.0f} ms over "
            f"{len(target)} (target < {TARGET_MS} ms: {verdict})"
        )
    return line + "."
