"""Training windows for the wake-word model: placement, loudness, noise, rooms (M1-07).

The model reads the last 16 embeddings of the speech embedding, which cover 1.975 s of
audio (`WINDOW_SAMPLES`). A positive window holds the word ending shortly before the
end of the window: that is the moment the live detector should fire. Everything is
numpy and stays in memory (AGENTS.md rule 4: no audio on disk).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from jarvis.backends.speech_embedding import STEP_SAMPLES
from jarvis.backends.speech_embedding import WINDOW_SAMPLES as EMBEDDING_SAMPLES

Floats = npt.NDArray[np.float32]

RATE = 16_000
WINDOW_EMBEDDINGS = 16
WINDOW_SAMPLES = EMBEDDING_SAMPLES + (WINDOW_EMBEDDINGS - 1) * STEP_SAMPLES  # 31,600: 1.975 s
WORD_END_S = (0.0, 0.3)  # how long before the window's end the word ends (positives)
PEAK_DBFS = (-26.0, -3.0)  # loudness of the speech: far from the microphone to close
NOISE_SNR_DB = (5.0, 35.0)
BABBLE_SNR_DB = (8.0, 25.0)
ROOM_RT60_S = (0.15, 0.7)
ROOM_PROBABILITY = 0.6
BABBLE_PROBABILITY = 0.3
FLOOR = 1e-4  # a microphone's own noise, always there
NOISE_FLOOR_HZ = 60.0
DIRECT_TO_TAIL_DB = (-6.0, 8.0)  # the direct path's energy against the tail's


def rms(audio: Floats) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if len(audio) else 0.0


def room(audio: Floats, rng: np.random.Generator, rt60_s: float) -> Floats:
    """`audio` heard in a room: a direct path, then a random tail decaying 60 dB in `rt60_s`.

    The direct path is 6 dB below to 8 dB above the tail, whatever `rt60_s`: near the
    microphone or across the room.
    """
    length = max(2, int(rt60_s * RATE))
    response = rng.standard_normal(length) * np.exp(-6.9 * np.arange(length) / length)
    direct_db = rng.uniform(*DIRECT_TO_TAIL_DB)
    response[0] = 10 ** (direct_db / 20) * np.sqrt(np.sum(response[1:] ** 2))
    response /= np.sqrt(np.sum(response**2))
    size = len(audio) + length - 1
    wet = np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(response, size), size)
    return wet[: len(audio)].astype(np.float32)


def coloured_noise(samples: int, rng: np.random.Generator, exponent: float) -> Floats:
    """Noise whose power falls as 1/f**exponent (0 white, 1 pink, 2 brown), RMS 1.

    The slope stops at `NOISE_FLOOR_HZ`: below it, brown noise would put almost all its
    power where the speech embedding does not listen (it starts at 60 Hz), and the
    signal-to-noise ratios asked for would not be the ones the model hears.
    """
    spectrum = np.fft.rfft(rng.standard_normal(samples))
    frequencies = np.maximum(np.fft.rfftfreq(samples, 1 / RATE), NOISE_FLOOR_HZ)
    noise = np.fft.irfft(spectrum / frequencies ** (exponent / 2), samples)
    level = rms(noise.astype(np.float32))
    return (noise / level if level else noise).astype(np.float32)


def place(audio: Floats, end: int) -> Floats:
    """A window of `WINDOW_SAMPLES` where `audio` ends `end` samples before the end.

    What falls outside is cut: a negative `end` means `audio` goes on after the window.
    """
    window = np.zeros(WINDOW_SAMPLES, np.float32)
    stop = WINDOW_SAMPLES - end
    start = stop - len(audio)
    low, high = max(0, start), min(WINDOW_SAMPLES, stop)
    if high > low:
        window[low:high] = audio[low - start : high - start]
    return window


def augment(
    speech: Floats,
    rng: np.random.Generator,
    *,
    end_s: float,
    babble: Sequence[Floats] = (),
    after: Floats | None = None,
) -> Floats:
    """One training window: `speech` ending `end_s` before the window's end, made realistic.

    `after` is speech that follows (the rest of a request: "Jarvis, quelle heure..."),
    starting 50 to 250 ms after `speech`. `babble` is other speech, one piece of which may
    play underneath, quieter. Then a room, a loudness, coloured noise and a floor.
    """
    end = int(end_s * RATE)
    window = place(speech, end)
    if after is not None:
        gap = int(rng.uniform(0.05, 0.25) * RATE)
        window = window + place(after, end - gap - len(after))
    window, level = _room_and_loudness(window, rng)
    if babble and rng.random() < BABBLE_PROBABILITY:
        other = babble[int(rng.integers(len(babble)))]
        start = int(rng.integers(-len(other), WINDOW_SAMPLES))
        under = place(other, WINDOW_SAMPLES - start - len(other))
        if rms(under) > 0:  # the level of the speech itself, not of the window it fills
            snr = rng.uniform(*BABBLE_SNR_DB)
            window = window + under * (level / rms(other) / 10 ** (snr / 20))
    return _noise(window, rng, level)


def roughen(audio: Floats, rng: np.random.Generator) -> Floats:
    """A whole clip made like a training window: room, loudness, coloured noise, floor.

    For Common Voice clips, which are kept only as embeddings: the negatives must
    have rooms and noise as often as the positives, or the model learns that noise
    means the word.
    """
    if not len(audio):
        return audio
    audio, level = _room_and_loudness(np.asarray(audio, np.float32), rng)
    return _noise(audio, rng, level)


def _room_and_loudness(audio: Floats, rng: np.random.Generator) -> tuple[Floats, float]:
    if rng.random() < ROOM_PROBABILITY:
        audio = room(audio, rng, rng.uniform(*ROOM_RT60_S))
    peak = float(np.abs(audio).max())
    if peak == 0:
        return audio, 1e-2
    audio = audio * np.float32(10 ** (rng.uniform(*PEAK_DBFS) / 20) / peak)
    return audio, rms(audio[np.abs(audio) > 0.1 * np.abs(audio).max()])


def _noise(audio: Floats, rng: np.random.Generator, level: float) -> Floats:
    snr = rng.uniform(*NOISE_SNR_DB)
    noise = coloured_noise(len(audio), rng, float(rng.choice([0.0, 1.0, 2.0])))
    audio = audio + noise * np.float32(level / 10 ** (snr / 20))
    audio = audio + rng.standard_normal(len(audio)).astype(np.float32) * np.float32(FLOOR)
    return np.asarray(np.clip(audio, -1.0, 1.0), np.float32)


def noise_window(rng: np.random.Generator) -> Floats:
    """A window with no speech: coloured noise at a random level (a negative)."""
    noise = coloured_noise(WINDOW_SAMPLES, rng, float(rng.uniform(0.0, 2.0)))
    level = 10 ** (float(rng.uniform(-60.0, -20.0)) / 20)
    return np.asarray(np.clip(noise * level, -1.0, 1.0), np.float32)
