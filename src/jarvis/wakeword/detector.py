"""The wake word, live: a `WakeWordDetector` over the microphone's audio (ticket M1-07).

Every 80 ms frame gives one speech embedding (`EmbeddingStream`, 1.3 ms on one CPU
thread); the model scores the last 16 (about 2 s). The scores are those the model gave
in training and measurement, where each clip was embedded whole: the same embeddings,
the same windows.

After creation or `reset`, the past is a microphone's quiet (the same noise floor as
around the training clips), so the first frames are scored like any other. The quiet's
15 embeddings are computed once and reused.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import numpy.typing as npt

from jarvis.backends.speech_embedding import (
    STEP_SAMPLES,
    WINDOW_SAMPLES,
    EmbeddingStream,
    SpeechEmbedder,
)
from jarvis.wakeword import clips
from jarvis.wakeword.clips import WINDOW_EMBEDDINGS
from jarvis.wakeword.model import WakeWordModel

Floats = npt.NDArray[np.float32]

# Enough quiet for the 15 embeddings before the first frame, and the audio that frame's
# embedding also reads.
_QUIET_SAMPLES = WINDOW_SAMPLES - STEP_SAMPLES + (WINDOW_EMBEDDINGS - 1) * STEP_SAMPLES
_TAIL_SAMPLES = WINDOW_SAMPLES - STEP_SAMPLES


def quiet() -> Floats:
    """The quiet heard before the first frame: a fixed noise floor, 1.9 s."""
    rng = np.random.default_rng(0)
    return (rng.standard_normal(_QUIET_SAMPLES) * clips.FLOOR).astype(np.float32)


class StreamingWakeWord:
    """Whether "Jarvis" was just said, every 80 ms of audio. Not thread-safe."""

    frame_samples = STEP_SAMPLES

    def __init__(self, embedder: SpeechEmbedder, model: WakeWordModel) -> None:
        self._stream = EmbeddingStream(embedder)
        self._model = model
        self._recent: deque[Floats] = deque(maxlen=WINDOW_EMBEDDINGS)
        self._quiet = quiet()
        self._primer: Floats | None = None
        self.reset()

    @property
    def word(self) -> str:
        return self._model.word

    @property
    def threshold(self) -> float:
        """The threshold chosen in training; the configuration may override it."""
        return self._model.threshold

    def score(self, frame: Floats) -> float:
        if len(frame) != STEP_SAMPLES:
            raise ValueError(f"expected {STEP_SAMPLES} samples, got {len(frame)}")
        self._recent.extend(self._stream.push(frame))
        window = np.stack(self._recent)[None]
        return float(self._model.score(window)[0])

    def reset(self) -> None:
        self._stream.reset()
        if self._primer is None:
            self._primer = self._stream.push(self._quiet)  # leaves the quiet's tail in it
        else:
            self._stream.push(self._quiet[-_TAIL_SAMPLES:])  # completes no embedding
        self._recent.clear()
        self._recent.extend(self._primer)
