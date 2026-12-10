"""Echo cancellation with WebRTC's audio processing module, from LiveKit (ticket M1-13).

LiveKit's Python SDK (Apache-2.0) wraps WebRTC's APM, whose echo canceller (AEC3)
finds the delay between the speaker and the microphone by itself. Its native library
bundles the whole WebRTC stack, including FFmpeg under LGPL-2.1, accepted in the Jarvis
process by Ben (ADR 0016). Only the echo canceller and the high-pass filter are on: noise
suppression and gain control would change what Silero, the wake word and Whisper hear.

The APM works on 10 ms frames of 16-bit samples; this adapter keeps what is left of each
block for the next one, on both sides.

On generated arrays (a speech-like signal through a generated room, 20 to 300 ms of
delay), it removes 30 to 64 dB of echo after 3 s, and a person speaking over it loses
3 to 5 dB.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from jarvis.backends import BackendMissingError
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioArray

FRAME_SAMPLES = CAPTURE_SAMPLE_RATE // 100  # 10 ms, the APM's only frame length
INSTALL_HINT = "uv sync --extra aec"


def _to_int16(samples: AudioArray) -> bytearray:
    return bytearray((np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes())


class LiveKitEchoCanceller:
    """`EchoCanceller` on LiveKit's APM; `load()` raises when the extra is missing."""

    def __init__(self, apm: Any, frame_type: Any) -> None:
        self._apm = apm
        self._frame = frame_type
        self._played = np.zeros(0, np.float32)
        self._heard = np.zeros(0, np.float32)

    @classmethod
    def load(cls) -> LiveKitEchoCanceller:
        try:
            from livekit import rtc
        except ImportError as exc:
            raise BackendMissingError(
                f"livekit is not installed: run `{INSTALL_HINT}` (echo cancellation)"
            ) from exc
        apm = rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)
        return cls(apm, rtc.AudioFrame)

    def reference(self, samples: AudioArray) -> None:
        self._played = np.concatenate((self._played, samples.astype(np.float32)))
        while len(self._played) >= FRAME_SAMPLES:
            frame = self._make(self._played[:FRAME_SAMPLES])
            self._apm.process_reverse_stream(frame)
            self._played = self._played[FRAME_SAMPLES:]

    def cancel(self, samples: AudioArray) -> AudioArray:
        self._heard = np.concatenate((self._heard, samples.astype(np.float32)))
        done = len(self._heard) // FRAME_SAMPLES * FRAME_SAMPLES
        out = np.empty(done, np.float32)
        for start in range(0, done, FRAME_SAMPLES):
            frame = self._make(self._heard[start : start + FRAME_SAMPLES])
            # The delay is found by AEC3 itself; stating it did not help (ADR 0016).
            self._apm.set_stream_delay_ms(0)
            self._apm.process_stream(frame)
            cleaned = np.frombuffer(bytes(frame.data), np.int16)
            out[start : start + FRAME_SAMPLES] = cleaned.astype(np.float32) / 32767
        self._heard = self._heard[done:]
        return out

    def _make(self, samples: AudioArray) -> Any:
        return self._frame(_to_int16(samples), CAPTURE_SAMPLE_RATE, 1, FRAME_SAMPLES)
