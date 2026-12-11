"""The fake speaker encoder: a generated voice is a pitch (ticket M3-02)."""

from __future__ import annotations

import numpy as np

from jarvis.backends.factory import make_speaker_encoder
from jarvis.backends.fake import FakeSpeakerEncoder, pitch
from jarvis.shared.config import JarvisConfig, LLMSettings, SpeakerIdSettings
from jarvis.shared.engines import AudioChunk


def tone(hz: float, seconds: float, phase: float = 0.0, noise: float = 0.0) -> AudioChunk:
    t = np.arange(int(16_000 * seconds)) / 16_000
    samples = 0.3 * np.sin(2 * np.pi * hz * t + phase)
    samples += noise * np.random.default_rng(3).standard_normal(len(t))
    return AudioChunk(samples.astype(np.float32), 16_000)


async def test_one_generated_voice_has_one_vector_and_another_voice_another() -> None:
    encoder = FakeSpeakerEncoder()
    first = await encoder.embed(tone(200, 1.0))
    again = await encoder.embed(tone(200, 2.3, phase=1.0, noise=0.05))
    other = await encoder.embed(tone(320, 1.0))
    np.testing.assert_array_equal(first, again)
    assert float(first @ other) < 0.5 and np.isclose(np.linalg.norm(first), 1.0)
    assert pitch(tone(200, 1.0).samples) == 200


def test_the_factory_makes_the_configured_encoder() -> None:
    config = JarvisConfig(llm=LLMSettings(model="m"), speaker_id=SpeakerIdSettings(backend="fake"))
    assert isinstance(make_speaker_encoder(config), FakeSpeakerEncoder)
