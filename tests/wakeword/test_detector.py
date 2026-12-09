"""The live wake-word detector (ticket M1-07): generated audio, a stand-in network.

The speech embedding's own front end (log-mel) runs for real; the ONNX network is
replaced by an average of each window, so that any misalignment changes the scores.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from jarvis.backends.speech_embedding import STEP_SAMPLES, SpeechEmbedder
from jarvis.shared.engines import WakeWordDetector
from jarvis.wakeword import evaluate
from jarvis.wakeword.detector import StreamingWakeWord, quiet
from jarvis.wakeword.model import INPUT_SIZE, WakeWordModel


class AveragingSession:
    """Each 76x32 log-mel window becomes its time-average, three times over (96 values)."""

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[Any]:
        mels = input_feed["log_mel"][..., 0]
        return [np.tile(mels.mean(axis=1), 3)]


def model(threshold: float = 0.7) -> WakeWordModel:
    rng = np.random.default_rng(3)
    layers = [
        (rng.standard_normal((a, b)).astype(np.float32) * 0.05, np.zeros(b, np.float32))
        for a, b in ((INPUT_SIZE, 8), (8, 1))
    ]
    mean = np.full(INPUT_SIZE, -5.0, np.float32)
    return WakeWordModel("Jarvis", mean, np.ones(INPUT_SIZE, np.float32), layers, threshold)


def detector() -> StreamingWakeWord:
    return StreamingWakeWord(SpeechEmbedder(AveragingSession()), model())


def speech(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * 16_000)) / 16_000
    tone = 0.2 * np.sin(2 * np.pi * (180 + 40 * np.sin(3 * t)) * t)
    return (tone + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def stream_scores(wake: StreamingWakeWord, audio: np.ndarray) -> np.ndarray:
    frames = len(audio) // STEP_SAMPLES
    return np.array(
        [wake.score(audio[i * STEP_SAMPLES : (i + 1) * STEP_SAMPLES]) for i in range(frames)]
    )


def test_it_is_a_wake_word_detector() -> None:
    wake = detector()
    assert isinstance(wake, WakeWordDetector)
    assert wake.frame_samples == 1280
    assert wake.word == "Jarvis"
    assert wake.threshold == 0.7


def test_live_scores_equal_the_scores_of_the_whole_clip() -> None:
    wake = detector()
    audio = speech(3.2)  # 40 frames

    live = stream_scores(wake, audio)

    embedder = SpeechEmbedder(AveragingSession())
    whole = model().score(evaluate.sliding(embedder.embed(np.concatenate([quiet(), audio]))))
    assert len(whole) == len(live) == 40
    assert np.allclose(live, whole, atol=1e-6)
    assert np.ptp(live) > 0  # the stand-in network does tell frames apart


def test_reset_forgets_what_was_heard() -> None:
    wake = detector()
    first = stream_scores(wake, speech(1.0, seed=1))
    stream_scores(wake, speech(2.0, seed=2))

    wake.reset()

    assert np.allclose(stream_scores(wake, speech(1.0, seed=1)), first, atol=1e-6)


def test_a_frame_of_another_length_is_refused() -> None:
    with pytest.raises(ValueError, match="1280"):
        detector().score(np.zeros(1000, np.float32))
