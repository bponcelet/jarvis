"""Silero voice activity detection, frame by frame (ticket M1-06). A fake ONNX session: no model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from jarvis.backends import BackendMissingError
from jarvis.backends.fake import FakeVoiceActivityDetector
from jarvis.backends.silero import CONTEXT_SAMPLES, FRAME_SAMPLES, SileroVoiceActivityDetector
from jarvis.shared.engines import EngineUnavailableError, VoiceActivityDetector


class FakeSession:
    """Answers the frame's mean as the probability and counts the state forward."""

    def __init__(self) -> None:
        self.inputs: list[dict[str, np.ndarray]] = []

    def run(self, outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.inputs.append({name: value.copy() for name, value in feeds.items()})
        probability = np.array([[feeds["input"][0, CONTEXT_SAMPLES:].mean()]], np.float32)
        return [probability, feeds["h"] + 1, feeds["c"] + 2]


def frame(value: float) -> np.ndarray:
    return np.full(FRAME_SAMPLES, value, np.float32)


def test_each_frame_is_scored_with_the_state_and_context_of_the_previous_one() -> None:
    session = FakeSession()
    detector = SileroVoiceActivityDetector(session)
    first = np.linspace(0, 0.5, FRAME_SAMPLES, dtype=np.float32)

    assert detector.probability(first) == pytest.approx(0.25, abs=1e-3)
    assert detector.probability(frame(0.75)) == pytest.approx(0.75)

    one, two = session.inputs
    assert one["input"].shape == (1, CONTEXT_SAMPLES + FRAME_SAMPLES)
    assert not one["input"][0, :CONTEXT_SAMPLES].any()  # no context before the first frame
    np.testing.assert_array_equal(two["input"][0, :CONTEXT_SAMPLES], first[-CONTEXT_SAMPLES:])
    assert not one["h"].any() and (two["h"] == 1).all() and (two["c"] == 2).all()


def test_reset_forgets_the_previous_utterance() -> None:
    session = FakeSession()
    detector = SileroVoiceActivityDetector(session)
    detector.probability(frame(0.4))
    detector.reset()
    detector.probability(frame(0.4))

    after = session.inputs[-1]
    assert not after["h"].any() and not after["c"].any()
    assert not after["input"][0, :CONTEXT_SAMPLES].any()


def test_only_whole_frames_are_accepted() -> None:
    detector = SileroVoiceActivityDetector(FakeSession())
    with pytest.raises(ValueError):
        detector.probability(np.zeros(FRAME_SAMPLES - 1, np.float32))


def test_both_detectors_meet_the_interface() -> None:
    detectors = [SileroVoiceActivityDetector(FakeSession()), FakeVoiceActivityDetector()]
    for detector in detectors:
        assert isinstance(detector, VoiceActivityDetector)
        assert detector.frame_samples == FRAME_SAMPLES  # 32 ms at 16 kHz


def test_the_fake_detector_hears_energy_only() -> None:
    detector = FakeVoiceActivityDetector(level=0.02)
    assert detector.probability(frame(0.0)) == 0.0
    assert detector.probability(frame(0.1)) == 1.0
    assert detector.frames == 2
    with pytest.raises(ValueError):
        detector.probability(np.zeros(10, np.float32))


def test_a_model_that_cannot_be_opened_makes_the_engine_unavailable() -> None:
    def missing() -> FakeSession:
        raise FileNotFoundError("silero_vad_v6.onnx")

    with pytest.raises(EngineUnavailableError, match="Silero VAD"):
        SileroVoiceActivityDetector.load(open_session=missing)


def test_a_missing_extra_says_how_to_install_it() -> None:
    def no_extra() -> FakeSession:
        raise BackendMissingError("Silero VAD comes with faster-whisper: run `uv sync`")

    with pytest.raises(BackendMissingError):
        SileroVoiceActivityDetector.load(open_session=no_extra)
