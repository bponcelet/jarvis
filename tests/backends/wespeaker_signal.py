"""The generated signal of the fbank reference (ticket M3-02): no recording, no random
draw, so the throwaway script that computed the reference with torchaudio and this
repository build the same samples (it copies this function)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

RATE = 16_000
LENGTH = 20_123  # about 1.26 s, not a whole number of frames


def reference_signal() -> npt.NDArray[np.float32]:
    t = np.arange(LENGTH, dtype=np.float64) / RATE
    voice = np.sin(2 * np.pi * (140 * t + 60 * t**2))  # a rising "pitch"
    harmonics = sum(np.sin(2 * np.pi * k * (140 * t + 60 * t**2)) / k for k in range(2, 12))
    hiss = np.sin(t * 98_765.4321) * np.sin(
        t * 12_345.678
    )  # two tones (about 1.7 and 2.2 kHz), deterministic
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)  # syllables
    samples = 0.25 * envelope * (voice + 0.5 * harmonics) + 0.02 * hiss + 0.01  # DC offset
    return samples.astype(np.float32)
