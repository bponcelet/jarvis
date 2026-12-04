"""Sample-rate conversion (ticket P-01): generated signals only, no audio files (AGENTS rule 4)."""

import numpy as np
import pytest

from jarvis.shared.engines import AudioChunk
from jarvis.shared.resample import Resampler, resample

RATES = [(48_000, 16_000), (44_100, 16_000), (24_000, 48_000), (24_000, 44_100), (16_000, 48_000)]


def tone(freq: float, rate: int, seconds: float = 1.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def peak_frequency(samples: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return float(np.fft.rfftfreq(len(samples), 1 / rate)[np.argmax(spectrum)])


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def middle(samples: np.ndarray, rate: int) -> np.ndarray:
    """Drop 100 ms at each end, where the filter sees the implicit silence around the signal."""
    return samples[rate // 10 : -rate // 10]


@pytest.mark.parametrize(("from_rate", "to_rate"), RATES)
def test_tone_keeps_its_frequency_level_and_duration(from_rate: int, to_rate: int) -> None:
    out = resample(AudioChunk(tone(1000, from_rate), from_rate), to_rate)

    assert out.sample_rate == to_rate
    assert out.samples.dtype == np.float32
    assert len(out.samples) == to_rate  # still 1 s
    assert peak_frequency(out.samples, to_rate) == pytest.approx(1000, abs=2)
    assert rms(middle(out.samples, to_rate)) == pytest.approx(0.5 / np.sqrt(2), rel=0.01)


def test_speech_band_passes_unchanged() -> None:
    # Speech energy that matters for recognition is below 6 kHz.
    out = resample(AudioChunk(tone(6000, 48_000), 48_000), 16_000)
    assert rms(middle(out.samples, 16_000)) == pytest.approx(0.5 / np.sqrt(2), rel=0.06)  # 0.5 dB


@pytest.mark.parametrize("freq", [9_000, 10_000, 15_000])
def test_frequencies_above_the_new_nyquist_do_not_alias(freq: int) -> None:
    # 16 kHz cannot represent anything above 8 kHz; without filtering it would fold back
    # into the speech band as a whistle.
    out = resample(AudioChunk(tone(freq, 48_000), 48_000), 16_000)
    assert rms(middle(out.samples, 16_000)) < 0.5 / np.sqrt(2) * 10 ** (-60 / 20)


@pytest.mark.parametrize(("from_rate", "to_rate"), RATES)
def test_block_by_block_matches_one_shot(from_rate: int, to_rate: int) -> None:
    # The microphone delivers ~20 ms blocks: joins between blocks must not click.
    signal = (np.random.default_rng(0).normal(0, 0.1, from_rate // 2)).astype(np.float32)
    whole = resample(AudioChunk(signal, from_rate), to_rate).samples

    resampler = Resampler(from_rate, to_rate)
    sizes = [0, 1, 7, 320, 1, 960, 4096]
    blocks, start = [], 0
    while start < len(signal):
        size = sizes[len(blocks) % len(sizes)]
        blocks.append(resampler.process(signal[start : start + size]))
        start += size
    blocks.append(resampler.flush())

    np.testing.assert_allclose(np.concatenate(blocks), whole, atol=1e-6)


def test_streaming_adds_only_a_few_milliseconds() -> None:
    resampler = Resampler(48_000, 16_000)
    assert resampler.latency_s < 0.005

    out = resampler.process(tone(1000, 48_000, seconds=0.1))
    assert len(out) >= 1600 - resampler.latency_s * 16_000 - 1


def test_resampler_can_be_reused_after_flush() -> None:
    resampler = Resampler(48_000, 16_000)
    first = np.concatenate([resampler.process(tone(1000, 48_000)), resampler.flush()])
    second = np.concatenate([resampler.process(tone(1000, 48_000)), resampler.flush()])
    np.testing.assert_array_equal(first, second)


def test_same_rate_is_a_copy() -> None:
    samples = tone(440, 16_000)
    resampler = Resampler(16_000, 16_000)
    out = resampler.process(samples)

    np.testing.assert_array_equal(out, samples)
    assert out is not samples
    assert resampler.latency_s == 0
    assert len(resampler.flush()) == 0


def test_output_stays_within_full_scale() -> None:
    square = np.sign(tone(1000, 48_000)).astype(np.float32)  # overshoots when band-limited
    out = resample(AudioChunk(square, 48_000), 16_000).samples
    assert out.max() <= 1.0 and out.min() >= -1.0


def test_empty_audio() -> None:
    assert len(resample(AudioChunk(np.zeros(0, np.float32), 48_000), 16_000).samples) == 0


@pytest.mark.parametrize(("from_rate", "to_rate"), [(0, 16_000), (16_000, -1)])
def test_invalid_rates_are_rejected(from_rate: int, to_rate: int) -> None:
    with pytest.raises(ValueError, match="sample rate"):
        Resampler(from_rate, to_rate)


def test_multichannel_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="mono"):
        Resampler(48_000, 16_000).process(np.zeros((10, 2), np.float32))
