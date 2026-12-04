"""Speech-to-text with faster-whisper (CTranslate2) on an NVIDIA GPU or the CPU (ticket P-02).

The model is loaded once and warmed up at startup. With `hardware: nvidia-cuda` it runs on
the GPU, and falls back to the CPU with a warning when CUDA cannot be used (driver, cuBLAS
missing, out of memory at load). Every other hardware uses the CPU until the whisper.cpp
backend exists.

Transcription runs in a worker thread (CTranslate2 releases the GIL), one call at a time.
The transcript text is personal data: it is returned, never logged (AGENTS rule 4 and
conventions). The audio is not kept after the call.
"""

from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import logging
import math
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from jarvis.backends import BackendMissingError
from jarvis.shared.config import Hardware, STTSettings
from jarvis.shared.engines import (
    AudioChunk,
    EngineUnavailableError,
    Transcriber,
    Transcript,
    UnsupportedLanguageError,
    require_capture_rate,
)

log = logging.getLogger(__name__)

INSTALL_HINT = "uv sync --extra voice --extra cuda"
WARM_UP_S = 1.0


class ModelLoader(Protocol):
    def __call__(
        self, name: str, *, device: str, compute_type: str, download_root: str | None
    ) -> Any: ...


def load_whisper_model(
    name: str, *, device: str, compute_type: str, download_root: str | None
) -> Any:
    """Create a `faster_whisper.WhisperModel` (downloads the model on first use)."""
    if device == "cuda":
        _load_cublas()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise BackendMissingError(
            f"faster-whisper is not installed: run `{INSTALL_HINT}` (cuda only for NVIDIA GPUs)"
        ) from exc
    return WhisperModel(name, device=device, compute_type=compute_type, download_root=download_root)


def _load_cublas() -> None:
    """Make the cuBLAS 12 libraries of the `cuda` extra visible to CTranslate2.

    CTranslate2 bundles cuDNN but expects cuBLAS on the system. Loading the libraries
    from the `nvidia-cublas-cu12` wheel first means no CUDA Toolkit install is needed.
    Without the wheel, nothing happens: a system-wide CUDA Toolkit still works, and if
    there is none the warm-up fails and the CPU fallback explains what to install.
    """
    try:
        spec = importlib.util.find_spec("nvidia.cublas")
    except ImportError:  # no nvidia package at all
        return
    if spec is None or not spec.submodule_search_locations:
        return
    root = Path(next(iter(spec.submodule_search_locations)))
    if sys.platform == "win32":
        folder = root / "bin"
        names = ["cublasLt64_12.dll", "cublas64_12.dll"]
    else:
        folder = root / "lib"
        names = ["libcublasLt.so.12", "libcublas.so.12"]
    for name in names:
        if (folder / name).exists():
            # Once loaded, later lookups by name resolve to these copies.
            ctypes.CDLL(str(folder / name), mode=getattr(ctypes, "RTLD_GLOBAL", 0))


class FasterWhisperTranscriber:
    """`Transcriber` backed by a loaded faster-whisper model. Create it with `load`."""

    def __init__(self, model: Any, *, device: str, settings: STTSettings) -> None:
        self._model = model
        self.device = device
        self._settings = settings
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls,
        settings: STTSettings,
        *,
        hardware: Hardware,
        load_model: ModelLoader | None = None,
    ) -> FasterWhisperTranscriber:
        """Load and warm up the model. Raises `EngineUnavailableError` if it cannot run."""
        loader = load_model or load_whisper_model
        attempts = [("cpu", settings.cpu_compute_type)]
        if hardware == "nvidia-cuda":
            attempts.insert(0, ("cuda", settings.compute_type))
        elif hardware != "cpu":
            log.warning(
                "faster-whisper has no %s support here: transcribing on the CPU (slower)",
                hardware,
            )

        for device, compute_type in attempts:
            started = time.perf_counter()
            try:
                model = loader(
                    settings.model,
                    device=device,
                    compute_type=compute_type,
                    download_root=settings.model_dir,
                )
                transcriber = cls(model, device=device, settings=settings)
                transcriber._warm_up()
            except BackendMissingError:
                raise
            except Exception as exc:
                if device == "cuda":
                    log.warning(
                        "faster-whisper cannot use CUDA (%s): falling back to the CPU, "
                        "transcription will be several times slower. Check the NVIDIA "
                        "driver and the cuBLAS libraries (`%s`).",
                        exc,
                        INSTALL_HINT,
                    )
                    continue
                raise EngineUnavailableError(
                    f"faster-whisper cannot load {settings.model!r} on the CPU: {exc}"
                ) from exc
            log.info(
                "faster-whisper %s ready on %s (%s) in %.1f s",
                settings.model,
                device,
                compute_type,
                time.perf_counter() - started,
                extra={"model": settings.model, "device": device, "compute_type": compute_type},
            )
            return transcriber
        raise AssertionError("the CPU attempt either returns or raises")

    def _warm_up(self) -> None:
        # The first call initialises CUDA kernels (slow), and is where a missing cuBLAS
        # shows up. Without the voice filter, so the decoder really runs.
        segments, _ = self._model.transcribe(
            np.zeros(int(16_000 * WARM_UP_S), np.float32),
            language="en",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        for _ in segments:
            pass

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        if not languages:
            raise ValueError("at least one language must be enabled")
        require_capture_rate(audio)
        supported = getattr(self._model, "supported_languages", None)
        if supported is not None:
            unknown = [lang for lang in languages if lang not in supported]
            if unknown:
                raise UnsupportedLanguageError(f"Whisper has no model for {unknown[0]!r}")
        if not np.any(audio.samples):
            return Transcript(
                text="", lang=languages[0], confidence=0.0, duration_s=audio.duration_s
            )
        return await asyncio.to_thread(self._transcribe, audio, tuple(languages))

    def _transcribe(self, audio: AudioChunk, languages: tuple[str, ...]) -> Transcript:
        started = time.perf_counter()
        with self._lock:
            try:
                lang = languages[0] if len(languages) == 1 else self._detect(audio, languages)
                segments, _ = self._model.transcribe(
                    audio.samples,
                    language=lang,
                    beam_size=self._settings.beam_size,
                    vad_filter=self._settings.vad_filter,
                    condition_on_previous_text=False,
                    without_timestamps=True,
                )
                kept = [s for s in segments if s.text.strip()]  # decoding happens here
            except Exception as exc:
                raise EngineUnavailableError(
                    f"faster-whisper failed on {self.device}: {exc}"
                ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000

        text = " ".join(s.text.strip() for s in kept)
        confidence = _confidence(kept) if text else 0.0
        log.info(
            "transcribed %.1f s of audio in %.0f ms on %s (%s)",
            audio.duration_s,
            elapsed_ms,
            self.device,
            lang,
            extra={
                "audio_s": round(audio.duration_s, 3),
                "stt_ms": round(elapsed_ms, 1),
                "device": self.device,
                "lang": lang,
            },
        )
        return Transcript(text=text, lang=lang, confidence=confidence, duration_s=audio.duration_s)

    def _detect(self, audio: AudioChunk, languages: tuple[str, ...]) -> str:
        """The most likely language among the enabled ones (Whisper knows about 100)."""
        # Without the voice filter: on audio with no speech at all, faster-whisper's
        # filtered detection fails instead of answering, and transcription returns "" anyway.
        _, _, probabilities = self._model.detect_language(audio.samples, vad_filter=False)
        scores = dict(probabilities)
        return max(languages, key=lambda lang: scores.get(lang, 0.0))


def _confidence(segments: Sequence[Any]) -> float:
    """Mean token probability: exp of the average log-probability, weighted by tokens."""
    weights = [max(len(s.tokens), 1) for s in segments]
    mean = sum(s.avg_logprob * w for s, w in zip(segments, weights, strict=True)) / sum(weights)
    return min(1.0, max(0.0, math.exp(mean)))


if TYPE_CHECKING:
    # mypy checks the full signature; `isinstance` on the protocol only checks names.
    def _check(transcriber: FasterWhisperTranscriber) -> Transcriber:
        return transcriber
