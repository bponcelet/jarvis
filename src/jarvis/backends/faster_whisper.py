"""Speech-to-text with faster-whisper (CTranslate2) on an NVIDIA GPU or the CPU (ticket P-02).

The model is loaded once and warmed up at startup. With `hardware: nvidia-cuda` it runs on
the GPU, and falls back to the CPU with a warning when CUDA cannot be used (driver, cuBLAS
missing, out of memory at load). Every other hardware uses the CPU until the whisper.cpp
backend exists.

Speech is transcribed while it is spoken (`open_session`, ADR 0009, ticket P-02b): text
is committed at pauses, so the end of the utterance only leaves a short final pass.

A short text per language that contains the assistant's name ("Bonjour Jarvis.") starts
the prompt of every decoding (ticket M1-05): without it "Bonjour Jarvis" came out "Bonjour
Jarvie" 9 times out of 10 on synthesized greetings. `hotwords` fixed the name too but
turned "Efface…" into "et fasse…"; a whole sentence did not. faster-whisper keeps only the
end of a long prompt and drops it after the first 30 s of audio, so a long utterance may lose
the sentence: rare for a voice turn.

Transcription runs in worker threads (CTranslate2 releases the GIL), one call at a time.
The transcript text is personal data: it is returned, never logged (AGENTS rule 4 and
conventions). Audio is dropped as soon as it is transcribed for good.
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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from jarvis.backends import BackendMissingError
from jarvis.shared.buffered_session import BufferedSession
from jarvis.shared.config import Hardware, STTSettings
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioArray,
    AudioChunk,
    EngineUnavailableError,
    Transcriber,
    Transcript,
    TranscriptionSession,
    UnsupportedLanguageError,
    require_capture_rate,
)

log = logging.getLogger(__name__)

INSTALL_HINT = "uv sync --extra voice --extra cuda"
WARM_UP_S = 1.0
DETECTION_SPEECH_S = 1.0  # speech needed before detecting the language of a session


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


SpeechFinder = Callable[[AudioArray], list[tuple[int, int]]]
"""Speech regions of 16 kHz audio as (start, end) samples, split at pauses."""


def silero_speech_finder(pause_s: float) -> SpeechFinder:
    """Silero VAD (bundled with faster-whisper), splitting speech at `pause_s` of silence."""

    def find(audio: AudioArray) -> list[tuple[int, int]]:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        options = VadOptions(min_silence_duration_ms=round(pause_s * 1000), speech_pad_ms=100)
        return [(c["start"], c["end"]) for c in get_speech_timestamps(audio, options)]

    return find


class FasterWhisperTranscriber:
    """`Transcriber` backed by a loaded faster-whisper model. Create it with `load`."""

    def __init__(
        self,
        model: Any,
        *,
        device: str,
        settings: STTSettings,
        find_speech: SpeechFinder | None = None,
        prompts: Mapping[str, str] | None = None,
    ) -> None:
        self._model = model
        self.device = device
        self._settings = settings
        self.prompts = {
            lang: text.strip() for lang, text in (prompts or {}).items() if text.strip()
        }
        self._find_speech = find_speech or silero_speech_finder(settings.commit_pause_s)
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls,
        settings: STTSettings,
        *,
        hardware: Hardware,
        load_model: ModelLoader | None = None,
        find_speech: SpeechFinder | None = None,
        prompts: Mapping[str, str] | None = None,
    ) -> FasterWhisperTranscriber:
        """Load and warm up the model. Raises `EngineUnavailableError` if it cannot run.

        `prompts`: per language, a sentence with the words to write as configured, such as
        the assistant's name; it comes before the text already committed.
        """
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
                transcriber = cls(
                    model,
                    device=device,
                    settings=settings,
                    find_speech=find_speech,
                    prompts=prompts,
                )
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

    def open_session(self, languages: Sequence[str]) -> TranscriptionSession:
        checked = self._check_languages(languages)
        if not self._settings.incremental:
            return BufferedSession(self, checked)
        return FasterWhisperSession(self, checked)

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        checked = self._check_languages(languages)
        require_capture_rate(audio)
        if not np.any(audio.samples):
            return Transcript(text="", lang=checked[0], confidence=0.0, duration_s=audio.duration_s)
        return await asyncio.to_thread(self._transcribe, audio, checked)

    def _check_languages(self, languages: Sequence[str]) -> tuple[str, ...]:
        if not languages:
            raise ValueError("at least one language must be enabled")
        supported = getattr(self._model, "supported_languages", None)
        if supported is not None:
            unknown = [lang for lang in languages if lang not in supported]
            if unknown:
                raise UnsupportedLanguageError(f"Whisper has no model for {unknown[0]!r}")
        return tuple(languages)

    def _transcribe(self, audio: AudioChunk, languages: tuple[str, ...]) -> Transcript:
        started = time.perf_counter()
        lang = languages[0] if len(languages) == 1 else self._detect(audio.samples, languages)
        kept = self._decode(audio.samples, lang)
        elapsed_ms = (time.perf_counter() - started) * 1000

        text = _join(kept)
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
        return Transcript(
            text=text,
            lang=lang,
            confidence=_confidence(kept) if text else 0.0,
            duration_s=audio.duration_s,
        )

    def _decode(self, samples: AudioArray, lang: str, prompt: str | None = None) -> list[Any]:
        """Segments with text, decoded under the model lock. Worker threads only."""
        with self._lock:
            try:
                segments, _ = self._model.transcribe(
                    samples,
                    language=lang,
                    beam_size=self._settings.beam_size,
                    vad_filter=self._settings.vad_filter,
                    condition_on_previous_text=False,
                    without_timestamps=True,
                    initial_prompt=self._prompt(lang, prompt),
                )
                return [s for s in segments if s.text.strip()]  # decoding happens here
            except Exception as exc:
                raise EngineUnavailableError(
                    f"faster-whisper failed on {self.device}: {exc}"
                ) from exc

    def _prompt(self, lang: str, committed: str | None) -> str | None:
        """The language's sentence with the assistant's name, then the text committed so far."""
        return " ".join(text for text in (self.prompts.get(lang), committed) if text) or None

    def _detect(self, samples: AudioArray, languages: tuple[str, ...]) -> str:
        """The most likely language among the enabled ones (Whisper knows about 100)."""
        with self._lock:
            try:
                # Without the voice filter: on audio with no speech at all, faster-whisper's
                # filtered detection fails instead of answering.
                _, _, probabilities = self._model.detect_language(samples, vad_filter=False)
            except Exception as exc:
                raise EngineUnavailableError(
                    f"faster-whisper failed on {self.device}: {exc}"
                ) from exc
        scores = dict(probabilities)
        return max(languages, key=lambda lang: scores.get(lang, 0.0))


@dataclass(frozen=True, slots=True)
class _PassResult:
    lang: str | None
    committed: int = 0  # samples now transcribed for good (0: none)
    segments: tuple[Any, ...] = ()
    tentative: str | None = None  # None: keep the previous tentative text


class FasterWhisperSession:
    """Incremental transcription of one utterance (ADR 0009).

    Every `pass_interval_s` of new audio, a background pass looks for the last pause
    of at least `commit_pause_s` in the uncommitted audio. If there is one, the audio
    up to the middle of that pause is transcribed and committed: its text is final, the
    audio is dropped, and the text becomes the context of later passes. Otherwise the
    pass only refreshes the tentative text shown by `partial`. `finish` transcribes
    what is left. One pass at a time; state only changes on the event loop.
    """

    def __init__(self, transcriber: FasterWhisperTranscriber, languages: tuple[str, ...]):
        settings = transcriber._settings
        self._transcriber = transcriber
        self._languages = languages
        self._lang: str | None = languages[0] if len(languages) == 1 else None
        self._interval = round(settings.pass_interval_s * CAPTURE_SAMPLE_RATE)
        self._pause = round(settings.commit_pause_s * CAPTURE_SAMPLE_RATE)
        self._blocks: list[AudioArray] = []  # uncommitted audio
        self._buffered = 0
        self._fresh = 0  # samples since the last pass started
        self._total = 0
        self._committed: list[Any] = []
        self._tentative = ""
        self._task: asyncio.Task[None] | None = None
        self._error: Exception | None = None
        self._closed = False
        self._forgotten = False
        self._passes = 0
        self._commits = 0

    @property
    def buffered_s(self) -> float:
        """Uncommitted audio held in memory, in seconds."""
        return self._buffered / CAPTURE_SAMPLE_RATE

    def feed(self, audio: AudioChunk) -> None:
        self._check_open()
        require_capture_rate(audio)
        if not len(audio.samples):
            return
        self._blocks.append(audio.samples.copy())
        self._buffered += len(audio.samples)
        self._fresh += len(audio.samples)
        self._total += len(audio.samples)
        self._maybe_start_pass()

    def partial(self) -> str:
        return " ".join(t for t in (_join(self._committed), self._tentative) if t)

    async def drain(self) -> None:
        """Wait until no background pass is running (tests and diagnostics)."""
        while self._task is not None:
            await asyncio.wait({self._task})

    async def finish(self) -> Transcript:
        self._check_open()
        self._closed = True
        try:
            return await self._finish()
        finally:
            # Also when the caller cancels us (barge-in, Ctrl+C) or a pass failed: the
            # audio and the committed text go; the returned transcript keeps the text.
            self._forget()

    async def _finish(self) -> Transcript:
        started = time.perf_counter()
        await self.drain()
        device = self._transcriber.device
        if self._error is not None:
            raise _unavailable(self._error, device) from self._error
        audio = self._take()
        try:
            lang, tail = await asyncio.to_thread(
                self._final_pass, audio, self._lang, self._prompt()
            )
        except Exception as exc:
            raise _unavailable(exc, device) from exc
        final_ms = (time.perf_counter() - started) * 1000

        segments = [*self._committed, *tail]
        text = _join(segments)
        duration_s = self._total / CAPTURE_SAMPLE_RATE
        log.info(
            "transcribed %.1f s of audio incrementally: final pass %.0f ms after %d passes "
            "(%d commits) on %s (%s)",
            duration_s,
            final_ms,
            self._passes,
            self._commits,
            self._transcriber.device,
            lang,
            extra={
                "audio_s": round(duration_s, 3),
                "final_ms": round(final_ms, 1),
                "passes": self._passes,
                "commits": self._commits,
                "device": self._transcriber.device,
                "lang": lang,
            },
        )
        return Transcript(
            text=text,
            lang=lang,
            confidence=_confidence(segments) if text else 0.0,
            duration_s=duration_s,
        )

    async def cancel(self) -> None:
        self._closed = True
        task = self._task
        self._forget()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    # --- Background passes (event loop) ----------------------------------------------------

    def _maybe_start_pass(self) -> None:
        if self._closed or self._task is not None or self._error is not None:
            return
        if self._fresh < self._interval:
            return
        self._fresh = 0
        audio = self._snapshot()
        self._task = asyncio.get_running_loop().create_task(
            self._background_pass(audio, self._lang, self._prompt())
        )

    async def _background_pass(
        self, audio: AudioArray, lang: str | None, prompt: str | None
    ) -> None:
        try:
            result = await asyncio.to_thread(self._pass, audio, lang, prompt)
        except Exception as exc:
            self._error = exc
            return
        finally:
            self._task = None
        if self._forgotten:
            return
        self._passes += 1
        if result.lang is not None:
            self._lang = result.lang
        if result.committed:
            self._drop_prefix(result.committed)
            self._committed.extend(result.segments)
            self._commits += 1
            self._tentative = ""
        elif result.tentative is not None:
            self._tentative = result.tentative
        self._maybe_start_pass()

    # --- Passes (worker thread) -------------------------------------------------------------

    def _pass(self, audio: AudioArray, lang: str | None, prompt: str | None) -> _PassResult:
        transcriber = self._transcriber
        speech = transcriber._find_speech(audio)
        if not speech:
            return _PassResult(lang)
        if lang is None:
            if sum(end - start for start, end in speech) < DETECTION_SPEECH_S * CAPTURE_SAMPLE_RATE:
                return _PassResult(lang)  # too little speech to tell the language yet
            lang = transcriber._detect(audio, self._languages)
        cut = _last_pause(speech, len(audio), self._pause)
        if cut:
            segments = transcriber._decode(audio[:cut], lang, prompt)
            return _PassResult(lang, committed=cut, segments=tuple(segments))
        return _PassResult(lang, tentative=_join(transcriber._decode(audio, lang, prompt)))

    def _final_pass(
        self, audio: AudioArray, lang: str | None, prompt: str | None
    ) -> tuple[str, list[Any]]:
        transcriber = self._transcriber
        if not np.any(audio):
            return lang or self._languages[0], []
        # The voice filter also skips a final pass on silence; without it, always decode.
        if transcriber._settings.vad_filter and not transcriber._find_speech(audio):
            return lang or self._languages[0], []
        if lang is None:
            lang = transcriber._detect(audio, self._languages)
        return lang, transcriber._decode(audio, lang, prompt)

    # --- Buffer -------------------------------------------------------------------------------

    def _snapshot(self) -> AudioArray:
        if len(self._blocks) != 1:
            self._blocks = [
                np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
            ]
        return self._blocks[0]

    def _take(self) -> AudioArray:
        audio = self._snapshot()
        self._drop()
        return audio

    def _drop_prefix(self, samples: int) -> None:
        rest = self._snapshot()[samples:].copy()  # a view would keep the committed audio
        self._blocks = [rest]
        self._buffered = len(rest)

    def _drop(self) -> None:
        self._blocks = []
        self._buffered = 0
        self._tentative = ""

    def _forget(self) -> None:
        """Drop audio and text for good, and stop the pass in flight (its result is ignored)."""
        self._forgotten = True
        self._drop()
        self._committed = []
        if self._task is not None:
            self._task.cancel()  # the worker thread completes its pass; nothing is applied

    def _prompt(self) -> str | None:
        return _join(self._committed) or None

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the transcription session is closed")


def _last_pause(speech: Sequence[tuple[int, int]], length: int, pause: int) -> int:
    """Middle of the last pause in the audio (0 if none): inside silence, never in a word."""
    last_end = speech[-1][1]
    if length - last_end >= pause:
        return (last_end + length) // 2
    if len(speech) > 1:
        return (speech[-2][1] + speech[-1][0]) // 2
    return 0


def _unavailable(error: Exception, device: str) -> EngineUnavailableError:
    if isinstance(error, EngineUnavailableError):
        return EngineUnavailableError(str(error))
    return EngineUnavailableError(f"faster-whisper failed on {device}: {error}")


def _join(segments: Sequence[Any]) -> str:
    return " ".join(s.text.strip() for s in segments if s.text.strip())


def _confidence(segments: Sequence[Any]) -> float:
    """Mean token probability: exp of the average log-probability, weighted by tokens."""
    weights = [max(len(s.tokens), 1) for s in segments]
    mean = sum(s.avg_logprob * w for s, w in zip(segments, weights, strict=True)) / sum(weights)
    return min(1.0, max(0.0, math.exp(mean)))


if TYPE_CHECKING:
    # mypy checks the full signatures; `isinstance` on the protocols only checks names.
    def _check(transcriber: FasterWhisperTranscriber) -> Transcriber:
        return transcriber

    def _check_session(session: FasterWhisperSession) -> TranscriptionSession:
        return session
