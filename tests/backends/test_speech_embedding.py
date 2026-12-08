"""Google's speech_embedding front end and streaming (ticket M1-07). A fake ONNX session."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from jarvis.backends.speech_embedding import (
    EMBEDDING_SIZE,
    STEP_SAMPLES,
    WINDOW_SAMPLES,
    EmbeddingStream,
    SpeechEmbedder,
    log_mel,
    mel_matrix,
    windows,
)
from jarvis.shared.engines import EngineUnavailableError


class FakeSession:
    """Each window's embedding is its mean log-mel, repeated: same window, same embedding."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def run(self, outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        mels = feeds["log_mel"]
        self.batches.append(len(mels))
        means = mels.reshape(len(mels), -1).mean(axis=1)
        return [np.repeat(means[:, None], EMBEDDING_SIZE, axis=1).reshape(len(mels), 1, 1, -1)]


def speech_like(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    t = np.arange(round(seconds * 16_000)) / 16_000
    tone = np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 4 * t))
    return (0.1 * tone + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def test_the_mel_bands_cover_60_to_3800_hz() -> None:
    weights = mel_matrix()
    assert weights.shape == (257, 32)
    assert not weights[0].any()  # the DC bin
    hertz = np.linspace(0, 8000, 257)
    used = hertz[weights.sum(axis=1) > 0]
    assert used.min() > 60 and used.max() < 3800
    assert (weights.max(axis=0) > 0.5).all()  # every band has a peak


def test_775_ms_make_76_frames_and_one_window() -> None:
    mels = log_mel(speech_like(WINDOW_SAMPLES / 16_000))
    assert mels.shape == (76, 32) and mels.dtype == np.float32
    assert windows(mels).shape == (1, 76, 32)
    assert log_mel(np.zeros(399, np.float32)).shape == (0, 32)
    assert np.isfinite(log_mel(np.zeros(WINDOW_SAMPLES, np.float32))).all()  # log(0 + 0.001)


def test_a_clip_gives_one_embedding_every_80_ms() -> None:
    embedder = SpeechEmbedder(FakeSession())
    clip = speech_like(2.0)
    expected = (len(clip) - WINDOW_SAMPLES) // STEP_SAMPLES + 1
    assert embedder.embed(clip).shape == (expected, EMBEDDING_SIZE)
    assert embedder.embed(clip[: WINDOW_SAMPLES - 1]).shape == (0, EMBEDDING_SIZE)


def test_live_audio_gives_the_same_embeddings_as_the_whole_clip() -> None:
    embedder = SpeechEmbedder(FakeSession())
    clip = speech_like(3.0)
    stream = EmbeddingStream(embedder)
    live = [stream.push(clip[i : i + 160]) for i in range(0, len(clip), 160)]  # 10 ms blocks
    np.testing.assert_allclose(np.concatenate(live), embedder.embed(clip), rtol=1e-6)
    stream.reset()
    assert stream.push(clip[:STEP_SAMPLES]).shape == (0, EMBEDDING_SIZE)


def test_a_missing_model_says_how_to_make_it(tmp_path: Any) -> None:
    with pytest.raises(EngineUnavailableError, match="convert_speech_embedding"):
        SpeechEmbedder.load(str(tmp_path / "speech_embedding.onnx"))


def test_uneven_blocks_give_the_same_embeddings() -> None:
    embedder = SpeechEmbedder(FakeSession())
    clip = speech_like(2.5)
    stream = EmbeddingStream(embedder)
    sizes = np.random.default_rng(3).integers(1, 3_000, size=200)
    cuts = np.cumsum(sizes)
    blocks = np.split(clip, cuts[cuts < len(clip)])
    live = np.concatenate([stream.push(block) for block in blocks])
    np.testing.assert_allclose(live, embedder.embed(clip), rtol=1e-6)


def test_training_can_ask_for_more_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis.backends import speech_embedding

    opened: list[int] = []
    monkeypatch.setattr(speech_embedding.os.path, "exists", lambda path: True)
    monkeypatch.setattr(
        speech_embedding,
        "_open_session",
        lambda path, threads: opened.append(threads) or FakeSession(),
    )
    SpeechEmbedder.load("model.onnx")
    SpeechEmbedder.load("model.onnx", threads=4)
    assert opened == [1, 4]
