"""Google's speech_embedding, run with onnxruntime on the CPU (ticket M1-07, ADR 0012 note).

Google's model (Kaggle `google/speech-embedding`, Apache 2.0) turns 775 ms of 16 kHz audio
into one 96-value embedding, then one more every 80 ms. It computes its own log-mel
features; this module does the same in numpy, read from the model's graph:
- frames of 400 samples (25 ms) every 160 (10 ms), a periodic Hann window, no padding;
- the magnitude of a 512-point FFT, times a 32-band mel matrix (60 to 3,800 Hz, HTK mel
  scale, as `tf.signal.linear_to_mel_weight_matrix`);
- the natural log of that plus 0.001.

The convolutional network after it is converted to ONNX by
`scripts/convert_speech_embedding.py`, with Google's weights, and checked against the
original. The model file is not in the repository: the script writes it.

This module imports only numpy at load time, so the conversion script can use the same
front end (Python 3.11, no project dependencies).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from jarvis.backends import BackendMissingError
from jarvis.shared.engines import EngineUnavailableError

RATE = 16_000
FRAME_SAMPLES = 400  # 25 ms
HOP_SAMPLES = 160  # 10 ms
FFT_SIZE = 512
MEL_BANDS = 32
LOW_HZ, HIGH_HZ = 60.0, 3800.0
WINDOW_FRAMES = 76  # log-mel frames per embedding
WINDOW_SAMPLES = FRAME_SAMPLES + (WINDOW_FRAMES - 1) * HOP_SAMPLES  # 12,400: 775 ms
STEP_FRAMES = 8
STEP_SAMPLES = STEP_FRAMES * HOP_SAMPLES  # 1,280: one embedding every 80 ms
EMBEDDING_SIZE = 96
INSTALL_HINT = "uv sync --extra voice"

Floats = npt.NDArray[np.float32]


def mel_matrix() -> Floats:
    """Weights from the 257 FFT bins to the 32 mel bands, shape (257, 32)."""

    def to_mel(hertz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return 1127.0 * np.log1p(hertz / 700.0)

    bins = FFT_SIZE // 2 + 1
    bin_mel = to_mel(np.linspace(0.0, RATE / 2, bins)[1:])[:, None]  # the DC bin gets none
    edges = np.linspace(to_mel(np.array(LOW_HZ)), to_mel(np.array(HIGH_HZ)), MEL_BANDS + 2)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    rising = (bin_mel - lower) / (center - lower)
    falling = (upper - bin_mel) / (upper - center)
    weights = np.maximum(0.0, np.minimum(rising, falling))
    return np.pad(weights, [[1, 0], [0, 0]]).astype(np.float32)


_MEL = mel_matrix()
_HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME_SAMPLES) / FRAME_SAMPLES)).astype(
    np.float32
)


def log_mel(audio: Floats) -> Floats:
    """Log-mel frames of `audio` (16 kHz, float in [-1, 1]), shape (frames, 32)."""
    count = (len(audio) - FRAME_SAMPLES) // HOP_SAMPLES + 1
    if count <= 0:
        return np.zeros((0, MEL_BANDS), np.float32)
    starts = HOP_SAMPLES * np.arange(count)[:, None]
    frames = np.asarray(audio, np.float32)[starts + np.arange(FRAME_SAMPLES)[None, :]]
    magnitude = np.abs(np.fft.rfft(frames * _HANN, n=FFT_SIZE)).astype(np.float32)
    return np.log(magnitude @ _MEL + np.float32(0.001)).astype(np.float32)


def windows(mels: Floats) -> Floats:
    """The 76-frame windows of `mels`, one every 8 frames, shape (n, 76, 32)."""
    count = (len(mels) - WINDOW_FRAMES) // STEP_FRAMES + 1
    if count <= 0:
        return np.zeros((0, WINDOW_FRAMES, MEL_BANDS), np.float32)
    starts = STEP_FRAMES * np.arange(count)[:, None]
    return np.asarray(mels[starts + np.arange(WINDOW_FRAMES)[None, :]], np.float32)


class OnnxSession(Protocol):
    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[Any]: ...


class SpeechEmbedder:
    """Embeddings of 16 kHz audio, one every 80 ms once 775 ms are heard.

    `embed` takes a whole clip (training, evaluation); `EmbeddingStream` follows live
    audio. Both give the same embeddings for the same audio. Create it with `load`.
    """

    def __init__(self, session: OnnxSession) -> None:
        self._session = session

    @classmethod
    def load(
        cls,
        path: str,
        open_session: Callable[[str], OnnxSession] | None = None,
        *,
        threads: int = 1,
    ) -> SpeechEmbedder:
        """Open the converted model. Raises `EngineUnavailableError` if it is missing.

        One thread is enough live (1.3 ms every 80 ms); training uses more.
        """
        if open_session is None and not os.path.exists(path):
            raise EngineUnavailableError(
                f"no speech embedding model at {path}: run scripts/convert_speech_embedding.py"
            )
        try:
            session = open_session(path) if open_session else _open_session(path, threads)
        except BackendMissingError:
            raise
        except Exception as exc:
            raise EngineUnavailableError(f"cannot load the speech embedding: {exc}") from exc
        return cls(session)

    def embed_windows(self, mels: Floats) -> Floats:
        """Embeddings of log-mel windows (n, 76, 32), shape (n, 96)."""
        if len(mels) == 0:
            return np.zeros((0, EMBEDDING_SIZE), np.float32)
        (output,) = self._session.run(None, {"log_mel": mels[..., None].astype(np.float32)})
        return np.asarray(output, np.float32).reshape(len(mels), EMBEDDING_SIZE)

    def embed(self, audio: Floats, *, batch: int = 64) -> Floats:
        """Every embedding of a clip, shape (n, 96); none if it is shorter than 775 ms."""
        all_windows = windows(log_mel(audio))
        parts = [
            self.embed_windows(all_windows[i : i + batch])
            for i in range(0, len(all_windows), batch)
        ]
        return np.concatenate(parts) if parts else np.zeros((0, EMBEDDING_SIZE), np.float32)


class EmbeddingStream:
    """Live audio in, one embedding per 80 ms out, as `SpeechEmbedder.embed` would give."""

    def __init__(self, embedder: SpeechEmbedder) -> None:
        self._embedder = embedder
        self._audio = np.zeros(0, np.float32)

    def push(self, samples: Floats) -> Floats:
        """Add audio; return the embeddings it completes, shape (n, 96)."""
        self._audio = np.concatenate([self._audio, np.asarray(samples, np.float32)])
        count = (len(self._audio) - WINDOW_SAMPLES) // STEP_SAMPLES + 1
        if count <= 0:
            return np.zeros((0, EMBEDDING_SIZE), np.float32)
        used = WINDOW_SAMPLES + (count - 1) * STEP_SAMPLES
        result = self._embedder.embed(self._audio[:used])
        self._audio = self._audio[count * STEP_SAMPLES :]  # keep what the next window needs
        return result

    def reset(self) -> None:
        self._audio = np.zeros(0, np.float32)


def _open_session(path: str, threads: int) -> OnnxSession:
    try:
        import onnxruntime
    except ImportError as exc:
        raise BackendMissingError(f"onnxruntime is missing: run `{INSTALL_HINT}`") from exc
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = threads
    options.log_severity_level = 4
    return onnxruntime.InferenceSession(  # type: ignore[no-any-return]
        path, providers=["CPUExecutionProvider"], sess_options=options
    )
