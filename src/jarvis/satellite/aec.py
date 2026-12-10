"""What the speaker plays, given to the echo canceller (ticket M1-13, ADR 0016).

The speaker's callback hands each block to `EchoReference.played` on PortAudio's thread,
as it gives it to the sound card: before the sound leaves the speaker, so before its echo
reaches the microphone as long as the output latency is longer than one output block plus
about 2 ms of resampling (true of WASAPI's shared mode). The block goes to the event
loop, where the microphone's blocks go too, so the canceller sees both in the order they
happened; it is resampled to 16 kHz there.
"""

from __future__ import annotations

import asyncio
import contextlib

from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioArray, EchoCanceller
from jarvis.shared.resample import Resampler


class EchoReference:
    def __init__(
        self, canceller: EchoCanceller, device_rate: int, loop: asyncio.AbstractEventLoop
    ) -> None:
        self._canceller = canceller
        self._resampler = Resampler(device_rate, CAPTURE_SAMPLE_RATE)
        self._loop = loop

    def played(self, block: AudioArray) -> None:  # PortAudio thread
        with contextlib.suppress(RuntimeError):  # the loop is closing
            self._loop.call_soon_threadsafe(self._deliver, block.copy())

    def _deliver(self, block: AudioArray) -> None:  # event loop
        self._canceller.reference(self._resampler.process(block))
