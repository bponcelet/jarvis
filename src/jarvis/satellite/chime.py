"""The timer chime: two soft notes, generated in memory (no audio file, AGENTS rule 4)."""

from __future__ import annotations

import numpy as np

from jarvis.shared.engines import AudioChunk

SAMPLE_RATE = 24_000
NOTES_HZ = (880.0, 660.0)
NOTE_S = 0.22
GAP_S = 0.15
LEVEL = 0.3


def chime() -> AudioChunk:
    t = np.arange(int(NOTE_S * SAMPLE_RATE)) / SAMPLE_RATE
    envelope = np.exp(-t * 9) * np.minimum(1.0, t / 0.005)  # 5 ms attack: no click
    notes = [LEVEL * envelope * np.sin(2 * np.pi * hz * t) for hz in NOTES_HZ]
    gap = np.zeros(int(GAP_S * SAMPLE_RATE))
    samples = np.concatenate([notes[0], notes[1], gap]).astype(np.float32)
    return AudioChunk(samples, SAMPLE_RATE)
