"""Speaker embeddings with WeSpeaker's ECAPA-TDNN in ONNX, on the CPU (ticket M3-02).

The model is `Wespeaker/wespeaker-voxceleb-ecapa-tdnn512` on Hugging Face (Apache-2.0
weights, trained on VoxCeleb2; ADR 0020), at a pinned revision and sha256. It runs with
`onnxruntime` and no torch: the front end is computed here in numpy, as WeSpeaker's ONNX
inference does it with torchaudio (`wespeaker/bin/infer_onnx.py`):

- the waveform at int16 scale (`* (1 << 15)`), 16 kHz;
- Kaldi's fbank: 80 mel bands, 25 ms frames every 10 ms, a Hamming window, no dither, no
  energy; Kaldi's own defaults otherwise (DC offset removed, pre-emphasis 0.97, frames
  padded to 512 samples, power spectrum, mel scale 1127 ln(1 + f / 700) from 20 Hz to
  the Nyquist frequency, log floored at float32's epsilon);
- the mean over time subtracted from each band (no variance normalisation).

The features match torchaudio's to within the tolerance of a committed reference
(`tests/backends/references/wespeaker_fbank_reference.npy`). Only the last `max_seconds` of
an utterance are embedded, and the embedding is L2-normalised (cosine scoring).
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from jarvis.backends import BackendMissingError
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioChunk,
    EngineUnavailableError,
    require_capture_rate,
)

INSTALL_HINT = "uv sync --extra voice"

SAMPLE_RATE = 16_000
FRAME_LENGTH = 400  # 25 ms
FRAME_SHIFT = 160  # 10 ms
FFT_SIZE = 512  # the frame padded to a power of two
MEL_BANDS = 80
LOW_HZ = 20.0
PREEMPHASIS = 0.97
INT16_SCALE = float(1 << 15)
LOG_FLOOR = float(np.finfo(np.float32).eps)


def _mel(hz: npt.NDArray[np.float64] | float) -> Any:
    return 1127.0 * np.log(1.0 + np.asarray(hz) / 700.0)


@cache
def mel_banks() -> npt.NDArray[np.float64]:
    """Kaldi's triangular mel filters, (257, 80): over the 257 bins of a 512-point rfft,
    the last one (Nyquist) left out as Kaldi does."""
    low, high = _mel(LOW_HZ), _mel(SAMPLE_RATE / 2)
    delta = (high - low) / (MEL_BANDS + 1)
    band = np.arange(MEL_BANDS, dtype=np.float64)[:, None]
    left, center, right = low + band * delta, low + (band + 1) * delta, low + (band + 2) * delta
    mel = _mel(SAMPLE_RATE / FFT_SIZE * np.arange(FFT_SIZE // 2, dtype=np.float64))[None, :]
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))  # (80, 256)
    return np.concatenate([banks, np.zeros((MEL_BANDS, 1))], axis=1).T  # (257, 80)


@cache
def _hamming() -> npt.NDArray[np.float64]:
    n = np.arange(FRAME_LENGTH, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2 * math.pi * n / (FRAME_LENGTH - 1))


def fbank(samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Log-mel features (frames, 80) of 16 kHz audio in [-1, 1], their mean over time
    subtracted: what the model takes. Raises `ValueError` below one 25 ms frame."""
    if samples.ndim != 1:
        raise ValueError("fbank needs mono audio")
    count = 1 + (len(samples) - FRAME_LENGTH) // FRAME_SHIFT
    if len(samples) < FRAME_LENGTH or count < 1:
        raise ValueError("audio shorter than one 25 ms frame")
    wave = samples.astype(np.float64) * INT16_SCALE
    frames = np.lib.stride_tricks.sliding_window_view(wave, FRAME_LENGTH)[::FRAME_SHIFT][:count]
    frames = frames - frames.mean(axis=1, keepdims=True)  # DC offset
    previous = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)  # replicate pad
    frames = (frames - PREEMPHASIS * previous) * _hamming()
    power = np.abs(np.fft.rfft(frames, n=FFT_SIZE, axis=1)) ** 2  # (frames, 257)
    features = np.log(np.maximum(power @ mel_banks(), LOG_FLOOR))
    features -= features.mean(axis=0, keepdims=True)  # CMN, without CVN
    return features.astype(np.float32)


class Session(Protocol):
    def run(self, outputs: None, feeds: dict[str, Any]) -> list[Any]: ...


DIMENSION = 192  # the ECAPA-TDNN models' embedding size (the model's config.yaml)
# Raised whenever `fbank` or the input scale changes: old voiceprints then mean nothing
# with the same ONNX file, and their owners enrol again (ADR 0020).
FRONT_END_VERSION = 1


def model_id(model_sha256: str) -> str:
    """The id voiceprints record: the ONNX file's sha256 and the front end's version."""
    return f"{model_sha256.lower()}+fbank{FRONT_END_VERSION}"


class WespeakerEncoder:
    """`SpeakerEncoder` over WeSpeaker's ECAPA-TDNN ONNX model."""

    def __init__(
        self,
        session: Session,
        *,
        max_seconds: float = 10.0,
        dimension: int = DIMENSION,
        model_sha256: str = "unknown",
    ) -> None:
        self._session = session
        self._max_samples = int(max_seconds * CAPTURE_SAMPLE_RATE)
        self._dimension = dimension
        self._model_id = model_id(model_sha256)

    @property
    def model_id(self) -> str:
        """The ONNX file's sha256 and the front end's version."""
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @classmethod
    def load(
        cls, settings: SpeakerIdSettings, fetch: Callable[[], str] | None = None
    ) -> WespeakerEncoder:
        """Load the model; slow the first time (a 25 MB download), then from the cache."""
        try:
            path = (fetch or _hugging_face(settings))()
        except BackendMissingError:
            raise
        except Exception as exc:  # download or cache
            raise EngineUnavailableError(f"speaker model unavailable: {exc}") from exc
        if _sha256(Path(path)) != settings.model_sha256.lower():
            raise EngineUnavailableError(
                f"speaker model {settings.model_file}: not the expected file (sha256); "
                f"delete {path} to download it again, or check speaker_id.model_sha256"
            )
        try:
            import onnxruntime
        except ImportError as exc:
            raise BackendMissingError(
                f"onnxruntime is not installed: run `{INSTALL_HINT}`"
            ) from exc
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(settings.threads, _usable_cpus())
        options.inter_op_num_threads = 1
        # Idle threads sleep instead of spinning next to the wake word and the VAD.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            session = onnxruntime.InferenceSession(
                path, options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise EngineUnavailableError(f"speaker model unusable: {exc}") from exc
        encoder = cls(session, max_seconds=settings.max_seconds, model_sha256=settings.model_sha256)
        # One embedding now: the first call is slower, and the first turn should not pay it.
        # A model of another size fails here, not at someone's first words.
        encoder.embed_now(
            (0.1 * np.random.default_rng(0).standard_normal(CAPTURE_SAMPLE_RATE)).astype(np.float32)
        )
        return encoder

    async def embed(self, audio: AudioChunk) -> npt.NDArray[np.float32]:
        require_capture_rate(audio)
        if audio.samples.size == 0:
            raise ValueError("cannot embed empty audio")
        return await asyncio.to_thread(self.embed_now, audio.samples)

    def embed_now(self, samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """The embedding of 16 kHz mono audio, in this thread (`embed` uses another)."""
        features = fbank(samples[-self._max_samples :])  # the last max_seconds
        try:
            (vector,) = self._session.run(None, {"feats": features[None, :, :]})
        except Exception as exc:
            raise EngineUnavailableError(f"speaker model failed: {exc}") from exc
        vector = np.asarray(vector, np.float32).reshape(-1)
        if vector.size != self._dimension:
            raise EngineUnavailableError(
                f"speaker model gave {vector.size} values, not {self._dimension}"
            )
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm == 0.0:
            raise EngineUnavailableError("speaker model gave an empty embedding")
        return (vector / norm).astype(np.float32)


def _usable_cpus() -> int:
    """The CPUs this process may run on (affinity, as in a container), else all of them."""
    if hasattr(os, "sched_getaffinity"):  # Linux
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hugging_face(settings: SpeakerIdSettings) -> Callable[[], str]:
    def fetch() -> str:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise BackendMissingError(
                f"huggingface_hub is not installed: run `{INSTALL_HINT}`"
            ) from exc
        options: dict[str, Any] = {
            "revision": settings.model_revision,
            "cache_dir": settings.model_dir,
        }
        # The cache first: no request to the Hub at each start once the file is there.
        try:
            path = hf_hub_download(
                settings.model, settings.model_file, local_files_only=True, **options
            )
        except Exception:  # LocalEntryNotFoundError: not downloaded yet
            path = hf_hub_download(settings.model, settings.model_file, **options)
        return str(os.fspath(path))

    return fetch
