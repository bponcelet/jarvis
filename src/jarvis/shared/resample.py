"""Sample-rate conversion for audio streams (ticket P-01).

Sound cards run at their native rate (48 or 44.1 kHz), speech engines want
`CAPTURE_SAMPLE_RATE` (16 kHz) and speech synthesis produces its own rate
(24 kHz for Kokoro). Following the engine conventions in `jarvis.shared.engines`,
audio is converted once, at the edge (capture and playback), never inside an engine.

`Resampler` is a streaming polyphase resampler with a Kaiser-windowed sinc
low-pass filter, in numpy only:

- any rational ratio (48k to 16k, 44.1k to 16k, 24k to 48k...);
- blocks of any size, with filter state kept between them, so the output of
  block-by-block processing equals the one-shot output (no clicks at joins);
- about 85 dB attenuation above the lower Nyquist frequency (no aliasing) and a
  flat passband up to 92 % of it (7.3 kHz when converting to 16 kHz);
- the filter looks 2 ms ahead (`latency_s`); `flush()` returns that tail and
  realigns, so the full output has the same timing and duration as the input.
"""

from __future__ import annotations

from math import gcd

import numpy as np
import numpy.typing as npt

from jarvis.shared.engines import AudioArray, AudioChunk

ZERO_CROSSINGS = 32
"""Filter half-width, in periods of the slower rate: longer is sharper but adds delay."""
ROLLOFF = 0.92
"""Cutoff frequency as a fraction of the lower Nyquist frequency."""
KAISER_BETA = 8.6
"""Kaiser window shape: about 85 dB stopband attenuation."""
_BATCH = 4096
"""Output samples computed per vectorised step, to bound memory on long inputs."""


class Resampler:
    """Converts a mono float32 stream from `from_rate` to `to_rate` (Hz).

    Feed blocks with `process`, then call `flush` once at the end of the stream
    to get the last few milliseconds. After `flush` the resampler starts a new
    stream. Output samples are clipped to [-1.0, 1.0].
    """

    def __init__(self, from_rate: int, to_rate: int) -> None:
        if from_rate <= 0 or to_rate <= 0:
            raise ValueError(f"sample rates must be positive, got {from_rate} and {to_rate}")
        self.from_rate = from_rate
        self.to_rate = to_rate
        common = gcd(from_rate, to_rate)
        self._up = to_rate // common
        self._down = from_rate // common
        factor = max(self._up, self._down)

        # Low-pass prototype at the upsampled rate (from_rate * up), centred on tap `half`.
        half = 0 if self._up == self._down else ZERO_CROSSINGS * factor
        n = np.arange(-half, half + 1, dtype=np.float64)
        taps = np.sinc(ROLLOFF * n / factor) * np.kaiser(2 * half + 1, KAISER_BETA)
        taps *= self._up / taps.sum()  # unity gain once the zeros inserted by upsampling count
        self._delay = half
        self._taps_per_phase = -(-len(taps) // self._up)
        padded = np.zeros(self._taps_per_phase * self._up)
        padded[: len(taps)] = taps
        # _phases[p, t] weighs input (k // up - t) for output position k when k % up == p.
        self._phases: npt.NDArray[np.float64] = padded.reshape(self._taps_per_phase, self._up).T
        self._buffer: npt.NDArray[np.float64]
        self._start = self._received = self._produced = 0
        self._reset()

    @property
    def latency_s(self) -> float:
        """How far ahead the filter looks: the delay this resampler adds to a live stream."""
        return self._delay / (self.from_rate * self._up)

    def process(self, samples: AudioArray) -> AudioArray:
        """Convert one block; returns every output sample that can be computed so far."""
        if samples.ndim != 1:
            raise ValueError(f"audio must be mono (1-D), got shape {samples.shape}")
        if self._up == self._down:
            return samples.astype(np.float32, copy=True)
        self._buffer = np.concatenate([self._buffer, samples.astype(np.float64)])
        self._received += len(samples)
        # Output n needs input up to (n * down + delay) // up, which must have been received.
        available = -(-(self._received * self._up - self._delay) // self._down)
        return self._emit(available)

    def flush(self) -> AudioArray:
        """End the stream: return the remaining output, as if silence followed, and reset."""
        if self._up == self._down:
            return np.zeros(0, dtype=np.float32)
        total = -(-self._received * self._up // self._down)
        if total > self._produced:
            last_input = ((total - 1) * self._down + self._delay) // self._up
            missing = last_input + 1 - (self._start + len(self._buffer))
            if missing > 0:
                self._buffer = np.concatenate([self._buffer, np.zeros(missing)])
        out = self._emit(total)
        self._reset()
        return out

    def _reset(self) -> None:
        # The stream is preceded by silence: the buffer starts with enough zeros for output 0.
        self._buffer = np.zeros(self._taps_per_phase)
        self._start = -self._taps_per_phase  # absolute index of _buffer[0]
        self._received = 0
        self._produced = 0

    def _emit(self, end: int) -> AudioArray:
        parts = []
        offsets = np.arange(self._taps_per_phase)
        for first in range(self._produced, end, _BATCH):
            positions = np.arange(first, min(first + _BATCH, end)) * self._down + self._delay
            newest = positions // self._up - self._start
            window = self._buffer[newest[:, None] - offsets[None, :]]
            parts.append(np.einsum("nt,nt->n", self._phases[positions % self._up], window))
        self._produced = max(self._produced, end)

        # Forget input that no later output needs.
        oldest_needed = (self._produced * self._down + self._delay) // self._up
        drop = min(oldest_needed - (self._taps_per_phase - 1) - self._start, len(self._buffer))
        if drop > 0:
            self._buffer = self._buffer[drop:]
            self._start += drop

        if not parts:
            return np.zeros(0, dtype=np.float32)
        out: AudioArray = np.clip(np.concatenate(parts), -1.0, 1.0).astype(np.float32)
        return out


def resample(audio: AudioChunk, to_rate: int) -> AudioChunk:
    """Convert a whole chunk at once; same duration, new rate."""
    resampler = Resampler(audio.sample_rate, to_rate)
    samples = np.concatenate([resampler.process(audio.samples), resampler.flush()])
    return AudioChunk(samples, to_rate)
