"""WeSpeaker's model itself (ticket M3-02): downloads 25 MB once; `-m model`."""

from __future__ import annotations

import time

import numpy as np
import pytest

from jarvis.backends.wespeaker_onnx import WespeakerEncoder
from jarvis.shared.config import SpeakerIdSettings
from tests.backends.wespeaker_signal import reference_signal

pytestmark = pytest.mark.model


def test_the_pinned_model_loads_and_answers_192_numbers() -> None:
    encoder = WespeakerEncoder.load(SpeakerIdSettings())
    first = encoder.embed_now(reference_signal())
    again = encoder.embed_now(reference_signal())
    assert first.shape == (192,) and np.isclose(np.linalg.norm(first), 1.0)
    np.testing.assert_allclose(first, again, atol=1e-6)  # the same audio, the same vector


@pytest.mark.parametrize("seconds", [3, 10])
def test_embedding_takes_under_50_ms(seconds: int) -> None:
    encoder = WespeakerEncoder.load(SpeakerIdSettings())
    audio = np.tile(reference_signal(), 8)[: seconds * 16_000]
    encoder.embed_now(audio)  # warm up
    times = []
    for _ in range(15):
        started = time.perf_counter()
        encoder.embed_now(audio)
        times.append((time.perf_counter() - started) * 1000)
    assert float(np.median(times)) < 50.0, f"median {np.median(times):.1f} ms"
