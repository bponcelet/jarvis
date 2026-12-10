"""Echo cancellation with LiveKit's APM (ticket M1-13), on generated arrays only.

Skipped without the `aec` extra. No audio is read or written: the "speech" is noise
shaped by a syllable envelope, and the room is a generated impulse response.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioArray, EchoCanceller

pytest.importorskip("livekit")

from jarvis.backends.livekit_aec import FRAME_SAMPLES, LiveKitEchoCanceller

RATE = CAPTURE_SAMPLE_RATE


def speechlike(seconds: float, syllables_hz: float, seed: int) -> AudioArray:
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    envelope = np.clip(np.sin(2 * np.pi * syllables_hz * t), 0, None) ** 2
    taps = np.sin(2 * np.pi * 500 * np.arange(64) / RATE) * np.hanning(64)
    voiced = np.convolve(rng.standard_normal(n), taps, mode="same")
    return (0.3 * envelope * voiced / np.max(np.abs(voiced))).astype(np.float32)


def room(delay_s: float, seed: int = 3) -> np.ndarray:
    """The direct sound after `delay_s`, then a decaying tail (causal)."""
    rng = np.random.default_rng(seed)
    start = int(delay_s * RATE)
    tail = int(0.15 * RATE)
    response = np.zeros(start + tail)
    response[start] = 0.6
    response[start:] += rng.standard_normal(tail) * np.exp(-np.arange(tail) / (0.03 * RATE)) * 0.05
    return response


def db(signal: np.ndarray, residue: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(signal**2) / max(np.mean(residue**2), 1e-12)))


def run(canceller: LiveKitEchoCanceller, played: AudioArray, heard: AudioArray, block: int):
    out = []
    for start in range(0, len(heard), block):
        canceller.reference(played[start : start + block])
        out.append(canceller.cancel(heard[start : start + block]))
    return np.concatenate(out)


def test_it_is_an_echo_canceller() -> None:
    assert isinstance(LiveKitEchoCanceller.load(), EchoCanceller)


@pytest.mark.parametrize("delay_s", [0.02, 0.1, 0.3])
def test_jarvis_s_echo_is_removed_and_a_person_kept(delay_s: float) -> None:
    played = speechlike(10, 3.0, seed=1)
    echo = np.convolve(played, room(delay_s))[: len(played)].astype(np.float32)
    person = speechlike(10, 2.3, seed=2) * 0.8
    person[: len(person) // 2] = 0  # the person speaks over Jarvis in the second half
    out = run(LiveKitEchoCanceller.load(), played, echo + person, block=320)

    half, settled = len(played) // 2, 3 * RATE
    assert db(echo[settled:half], out[settled:half]) > 20  # 30 to 64 dB measured
    assert db(out[half:], person[half:]) > -8  # the person loses 3 to 5 dB


def test_any_block_size_comes_out_in_whole_frames() -> None:
    canceller = LiveKitEchoCanceller.load()
    silence = np.zeros(333, np.float32)
    lengths = []
    for _ in range(3):
        canceller.reference(silence)
        lengths.append(len(canceller.cancel(silence)))
    assert sum(lengths) == 999 // FRAME_SAMPLES * FRAME_SAMPLES
    assert all(n % FRAME_SAMPLES == 0 for n in lengths)


class Failing:
    def process_reverse_stream(self, frame: object) -> None:
        raise RuntimeError("native failure")

    def process_stream(self, frame: object) -> None:
        raise RuntimeError("native failure")


def test_a_failing_apm_lets_the_microphone_through(caplog: pytest.LogCaptureFixture) -> None:
    from livekit import rtc

    canceller = LiveKitEchoCanceller(Failing(), rtc.AudioFrame)
    heard = np.full(480, 0.25, np.float32)
    canceller.reference(heard)
    first = canceller.cancel(heard)
    second = canceller.cancel(heard)
    np.testing.assert_allclose(np.concatenate([first, second]), 0.25)
    assert len(first) + len(second) == 960  # nothing processed twice
    assert caplog.text.count("echo cancellation failed") == 1
