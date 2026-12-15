"""Microphone capture with push-to-talk (ticket P-01).

Holding the key records; releasing it ends the utterance. With `audio.mode: voice`, the
voice ends it instead (`end_of_speech`, M1-06). The microphone stream
stays open so recording starts without delay and a short pre-roll catches a word
started together with the press. Audio only lives in memory (AGENTS rule 4):
what is not part of a recording is dropped as soon as it leaves the pre-roll.

While the key is held, the audio can also be followed live (`LiveAudio`), so speech is
transcribed as it is spoken (ticket P-02b, ADR 0009).

Threads: PortAudio and the keyboard hook call back on their own threads; every
event is handed to the asyncio loop with `call_soon_threadsafe`, and
`PushToTalk` only runs on the loop, so it needs no lock.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol

import numpy as np

from jarvis.satellite import streams
from jarvis.satellite.devices import AudioDevice
from jarvis.satellite.keys import KeyListener
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioArray, AudioChunk, EchoCanceller
from jarvis.shared.resample import Resampler

log = logging.getLogger(__name__)


class Capture(Protocol):
    """Turns key events and 16 kHz audio blocks into recordings. Called on the event loop.

    `PushToTalk` ends an utterance when the key is released; `EndOfSpeech`
    (`audio.mode: voice`, M1-06) when the voice stops.
    """

    def key_down(self) -> None: ...

    def key_up(self) -> Recording | None: ...

    def audio(self, samples: AudioArray) -> Recording | None: ...


class LiveAudio(Protocol):
    """Follows a recording while the key is held. Called on the event loop."""

    def started(self) -> None:
        """The key was pressed: a recording begins."""

    def recorded(self, samples: AudioArray) -> None:
        """16 kHz mono audio added to the recording, pre-roll included, in order."""

    def ended(self) -> None:
        """The recording is complete (key released, voice stopped or `max_utterance_s`).

        Its `Recording` follows through `utterances`, in the same order.
        """

    def abandoned(self) -> None:
        """No recording will come: the press was too short, or nobody spoke after a tap."""


@dataclass(frozen=True, slots=True)
class Recording:
    """One push-to-talk utterance at `CAPTURE_SAMPLE_RATE`.

    `audio` starts up to `pre_roll_s` before the key press. `ended_monotonic` (the
    `PushToTalk` clock, `time.monotonic()` by default) is the end of speech, the start
    of the latency budget; `started_monotonic`, on the same clock, is when listening
    started (the key press, a tap, the name or the follow-up window opening).
    """

    audio: AudioChunk
    started_at: datetime
    ended_at: datetime
    ended_monotonic: float
    started_monotonic: float
    truncated: bool = False


class PreRoll:
    """The last `seconds` of audio before a recording starts; older audio is dropped."""

    def __init__(self, seconds: float) -> None:
        self._samples = round(seconds * CAPTURE_SAMPLE_RATE)
        self._blocks: deque[AudioArray] = deque()
        self._length = 0

    @property
    def seconds(self) -> float:
        """How much audio is kept now."""
        return self._length / CAPTURE_SAMPLE_RATE

    def keep(self, samples: AudioArray) -> None:
        if self._samples == 0:
            return
        self._blocks.append(samples)
        self._length += len(samples)
        self._trim(self._samples)

    def resize(self, seconds: float) -> None:
        """Keep `seconds` from now on; older audio beyond it is dropped at once."""
        self._samples = round(seconds * CAPTURE_SAMPLE_RATE)
        self._trim(self._samples)

    def take(self, seconds: float | None = None) -> list[AudioArray]:
        """The kept audio (its last `seconds` if given), oldest first; then empty."""
        if seconds is not None:
            self._trim(round(seconds * CAPTURE_SAMPLE_RATE))
        blocks = list(self._blocks)
        self._blocks.clear()
        self._length = 0
        return blocks

    def _trim(self, samples: int) -> None:
        if samples == 0:
            self._blocks.clear()
            self._length = 0
            return
        while self._blocks and self._length - len(self._blocks[0]) >= samples:
            self._length -= len(self._blocks.popleft())
        excess = self._length - samples
        if excess > 0:
            self._blocks[0] = self._blocks[0][excess:]
            self._length -= excess


class PushToTalk:
    """Turns key presses and 16 kHz audio blocks into recordings. Runs on the event loop."""

    def __init__(
        self,
        *,
        min_utterance_s: float,
        max_utterance_s: float,
        pre_roll_s: float,
        clock: Callable[[], float] = time.monotonic,
        live: LiveAudio | None = None,
    ) -> None:
        if not 0 <= min_utterance_s < max_utterance_s:
            raise ValueError("expected 0 <= min_utterance_s < max_utterance_s")
        self._min_s = min_utterance_s
        self._max_samples = round(max_utterance_s * CAPTURE_SAMPLE_RATE)
        self._pre_roll = PreRoll(pre_roll_s)
        self._clock = clock
        self._live = live
        self._state: Literal["idle", "recording", "capped"] = "idle"
        self._blocks: list[AudioArray] = []
        self._held = 0  # samples recorded since the press
        self._started_at = datetime.now(UTC)
        self._started_monotonic = 0.0

    def key_down(self) -> None:
        if self._state != "idle":
            return  # auto-repeat while the key is held
        self._state = "recording"
        self._blocks = self._pre_roll.take()
        self._held = 0
        self._started_at = datetime.now(UTC)
        self._started_monotonic = self._clock()
        if self._live is not None:
            self._live.started()
            for block in self._blocks:
                self._live.recorded(block)

    def key_up(self) -> Recording | None:
        state, self._state = self._state, "idle"
        if state != "recording":
            return None  # already cut at max_utterance_s, or a stray release
        if self._clock() - self._started_monotonic < self._min_s:
            log.debug("push-to-talk press shorter than min_utterance_s ignored")
            self._blocks = []
            if self._live is not None:
                self._live.abandoned()
            return None
        return self._finish(truncated=False)

    def audio(self, samples: AudioArray) -> Recording | None:
        if self._state == "idle":
            self._pre_roll.keep(samples)
        elif self._state == "recording":
            room = self._max_samples - self._held
            self._blocks.append(samples[:room])
            if self._live is not None:
                self._live.recorded(samples[:room])
            self._held += min(len(samples), room)
            if self._held >= self._max_samples:
                self._state = "capped"
                log.warning("push-to-talk recording cut at max_utterance_s")
                return self._finish(truncated=True)
        return None

    def _finish(self, *, truncated: bool) -> Recording:
        samples = np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
        self._blocks = []
        if self._live is not None:
            self._live.ended()
        return Recording(
            audio=AudioChunk(samples.astype(np.float32, copy=False), CAPTURE_SAMPLE_RATE),
            started_at=self._started_at,
            ended_at=datetime.now(UTC),
            ended_monotonic=self._clock(),
            started_monotonic=self._started_monotonic,
            truncated=truncated,
        )


class Microphone:
    """Input device opened at its native rate, delivering mono 16 kHz blocks on the event loop.

    With `echo`, Jarvis's own voice is removed from each block first (M1-13): everything
    that listens (wake word, end of speech, barge-in, transcription) gets the clean audio.
    """

    def __init__(
        self,
        device: AudioDevice,
        *,
        open_input: streams.InputOpener = streams.open_input,
        echo: EchoCanceller | None = None,
    ):
        self.device = device
        self._open = open_input
        self._echo = echo
        self._stream: streams.Stream | None = None

    def start(self, sink: Callable[[AudioArray], None]) -> None:
        """Start capturing; `sink` is called on the running event loop for each block."""
        loop = asyncio.get_running_loop()
        resampler = Resampler(self.device.sample_rate, CAPTURE_SAMPLE_RATE)

        def deliver(block: AudioArray) -> None:  # event loop
            mono = block.mean(axis=1, dtype=np.float32) if block.ndim == 2 else block
            samples = resampler.process(mono)
            if self._echo is not None:
                samples = self._echo.cancel(samples)  # whole 10 ms frames
            if len(samples):
                sink(samples)

        def on_block(block: AudioArray) -> None:  # PortAudio thread
            _call_soon(loop, deliver, block)

        self._stream = self._open(self.device, on_block=on_block)
        self._stream.start()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


async def utterances(
    microphone: Microphone, keys: KeyListener, capture: Capture
) -> AsyncIterator[Recording]:
    """Yield a recording each time `capture` ends an utterance (key released, voice stopped)."""
    loop = asyncio.get_running_loop()
    ready: asyncio.Queue[Recording] = asyncio.Queue()

    def release() -> None:
        if (recording := capture.key_up()) is not None:
            ready.put_nowait(recording)

    def audio(samples: AudioArray) -> None:
        if (recording := capture.audio(samples)) is not None:
            ready.put_nowait(recording)

    keys.start(
        on_down=lambda: _call_soon(loop, capture.key_down),
        on_up=lambda: _call_soon(loop, release),
    )
    try:
        microphone.start(audio)
        while True:
            yield await ready.get()
    finally:
        microphone.close()
        keys.stop()


def _call_soon[*Ts](
    loop: asyncio.AbstractEventLoop, callback: Callable[[*Ts], object], *args: *Ts
) -> None:
    # When the loop is closing, late events from the device threads are dropped.
    with contextlib.suppress(RuntimeError):
        loop.call_soon_threadsafe(callback, *args)
