"""Speaker output (ticket P-01).

The output stream stays open while the speaker is in use and plays silence when
idle, so a reply starts without the cost of opening the device. Chunks are
resampled from their own rate (24 kHz for Kokoro) to the device's native rate.
`stop()` silences the speaker within one device block and drops what was queued:
this is the barge-in hook of ticket P-04.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Iterable
from types import TracebackType

from jarvis.satellite import streams
from jarvis.satellite.devices import AudioDevice
from jarvis.shared.engines import AudioArray, AudioChunk
from jarvis.shared.resample import Resampler


class _Buffer:
    """FIFO of samples shared by the event loop (writer) and the PortAudio thread (reader)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._blocks: deque[AudioArray] = deque()
        self._length = 0

    def push(self, samples: AudioArray) -> None:
        if len(samples):
            with self._lock:
                self._blocks.append(samples)
                self._length += len(samples)

    def read_into(self, out: AudioArray) -> bool:
        """Fill `out`, padding with silence; True if the buffer ran empty."""
        written = 0
        with self._lock:
            while written < len(out) and self._blocks:
                block = self._blocks[0]
                take = min(len(block), len(out) - written)
                out[written : written + take] = block[:take]
                written += take
                if take == len(block):
                    self._blocks.popleft()
                else:
                    self._blocks[0] = block[take:]
            self._length -= written
            empty = self._length == 0
        out[written:] = 0.0
        return empty

    def empty(self) -> bool:
        with self._lock:
            return self._length == 0

    def clear(self) -> None:
        with self._lock:
            self._blocks.clear()
            self._length = 0


class Speaker:
    """Output device; use as a context manager around `play` calls."""

    def __init__(
        self, device: AudioDevice, *, open_output: streams.OutputOpener = streams.open_output
    ) -> None:
        self.device = device
        self._open = open_output
        self._stream: streams.Stream | None = None
        self._buffer = _Buffer()
        self._drained: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopped = False
        self._stop_requested = asyncio.Event()
        # Called on PortAudio's thread with each block given to the device, silence
        # included: the echo canceller's reference (M1-13).
        self.on_played: Callable[[AudioArray], None] | None = None

    def __enter__(self) -> Speaker:
        self._stream = self._open(self.device, fill=self._fill)
        self._stream.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._buffer.clear()
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    async def play(self, chunks: Iterable[AudioChunk] | AsyncIterable[AudioChunk]) -> bool:
        """Play `chunks` in order; True when everything was played, False if `stop()` was called.

        Returns once the last sample is handed to the device. An async stream (a
        synthesizer) is closed as soon as playback stops or is cancelled.
        """
        self._stopped = False
        self._loop = asyncio.get_running_loop()
        self._drained = asyncio.Event()
        self._stop_requested = asyncio.Event()
        source = _aiter(chunks)
        resampler: Resampler | None = None
        finished = False
        try:
            while (chunk := await self._next(source)) is not None:
                if resampler is None or resampler.from_rate != chunk.sample_rate:
                    if resampler is not None:
                        self._buffer.push(resampler.flush())
                    resampler = Resampler(chunk.sample_rate, self.device.sample_rate)
                self._buffer.push(resampler.process(chunk.samples))
                self._drained.clear()
            if resampler is not None and not self._stopped:
                self._buffer.push(resampler.flush())
                self._drained.clear()
                await self._drained.wait()
            finished = not self._stopped
            return finished
        finally:
            if not finished:
                self._buffer.clear()
            await source.aclose()
            aclose = getattr(chunks, "aclose", None)
            if aclose is not None:
                await aclose()

    async def _next(self, source: AsyncIterator[AudioChunk]) -> AudioChunk | None:
        """The next chunk; None at the end of the stream, or as soon as `stop()` is called.

        Barge-in must not wait for the synthesizer to finish its current sentence:
        on stop, the pending read is cancelled, which stops the synthesizer stream.
        """
        if self._stopped:
            return None
        pending = asyncio.ensure_future(anext(source, None))
        stop_requested = asyncio.ensure_future(self._stop_requested.wait())
        try:
            await asyncio.wait({pending, stop_requested}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop_requested.cancel()
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
        return None if pending.cancelled() else pending.result()

    def stop(self) -> None:
        """Silence the speaker now and make the current `play` return False. Call on the loop."""
        self._stopped = True
        self._buffer.clear()
        self._stop_requested.set()
        if self._drained is not None:
            self._drained.set()

    def _fill(self, out: AudioArray) -> None:  # PortAudio thread
        empty = self._buffer.read_into(out)
        if self.on_played is not None:
            self.on_played(out)
        drained, loop = self._drained, self._loop
        if empty and drained is not None and loop is not None and not drained.is_set():
            with contextlib.suppress(RuntimeError):  # the loop is closing
                loop.call_soon_threadsafe(self._notify_drained)

    def _notify_drained(self) -> None:  # event loop
        # Checked again here: play() may have queued more audio since the device thread looked.
        if self._drained is not None and self._buffer.empty():
            self._drained.set()


async def _aiter(
    chunks: Iterable[AudioChunk] | AsyncIterable[AudioChunk],
) -> AsyncGenerator[AudioChunk]:
    if isinstance(chunks, AsyncIterable):
        async for chunk in chunks:
            yield chunk
    else:
        for chunk in chunks:
            yield chunk
