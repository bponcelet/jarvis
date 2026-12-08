"""Training windows for the wake word (ticket M1-07). Generated signals only."""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.wakeword import clips
from jarvis.wakeword.clips import RATE, WINDOW_SAMPLES


def word(seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


def test_the_window_is_16_embeddings_long() -> None:
    assert WINDOW_SAMPLES == 12_400 + 15 * 1_280


@pytest.mark.parametrize("end", [0, 1_600, -2_000, WINDOW_SAMPLES + 10])
def test_place_puts_the_end_where_asked_and_cuts_the_rest(end: int) -> None:
    audio = np.arange(1, 8_001, dtype=np.float32)
    window = clips.place(audio, end)
    assert window.shape == (WINDOW_SAMPLES,)
    stop = WINDOW_SAMPLES - end
    if 0 < stop <= WINDOW_SAMPLES:
        assert window[stop - 1] == 8_000 and not window[stop:].any()
    elif stop > WINDOW_SAMPLES:
        assert window[-1] == 8_000 - (stop - WINDOW_SAMPLES)
    else:
        assert not window.any()


def test_a_long_sentence_fills_the_window_from_its_middle() -> None:
    audio = np.arange(1, 3 * WINDOW_SAMPLES + 1, dtype=np.float32)
    window = clips.place(audio, -WINDOW_SAMPLES)
    np.testing.assert_array_equal(window, audio[WINDOW_SAMPLES : 2 * WINDOW_SAMPLES])


def test_augment_keeps_the_word_audible_and_in_range() -> None:
    rng = np.random.default_rng(0)
    for _ in range(30):
        window = clips.augment(word(), rng, end_s=0.2, babble=[word(1.0)], after=word(0.8))
        assert window.shape == (WINDOW_SAMPLES,) and window.dtype == np.float32
        assert np.abs(window).max() <= 1.0
        speech = window[-int(0.7 * RATE) : -int(0.2 * RATE)]
        before = window[: int(0.5 * RATE)]
        assert clips.rms(speech) > 1.2 * clips.rms(
            before
        )  # the word stands out (5 dB SNR at worst)


def test_noise_colours_and_rooms() -> None:
    rng = np.random.default_rng(1)
    for exponent in (0.0, 1.0, 2.0):
        noise = clips.coloured_noise(RATE, rng, exponent)
        assert clips.rms(noise) == pytest.approx(1.0, rel=1e-3)
    brown = np.abs(np.fft.rfft(clips.coloured_noise(RATE, rng, 2.0)))
    assert brown[:200].mean() > 10 * brown[-2000:].mean()  # low frequencies dominate
    click = np.zeros(RATE, np.float32)
    click[0] = 1.0
    heard = clips.room(click, rng, 0.4)
    assert heard[0] > 0.2 and np.abs(heard[RATE // 10 : RATE // 5]).max() > 1e-4  # a tail
    assert np.abs(heard[int(0.41 * RATE) :]).max() < 1e-9  # FFT rounding only


def test_noise_windows_hold_no_loud_sound() -> None:
    rng = np.random.default_rng(2)
    assert all(np.abs(clips.noise_window(rng)).max() < 0.5 for _ in range(20))


def test_roughen_keeps_a_clip_s_length_and_adds_noise() -> None:
    rng = np.random.default_rng(4)
    clip = word(3.0)
    rough = clips.roughen(clip, rng)
    assert rough.shape == clip.shape and rough.dtype == np.float32
    assert np.abs(rough).max() <= 1.0 and not np.allclose(rough, clip)
    assert len(clips.roughen(np.zeros(0, np.float32), rng)) == 0
