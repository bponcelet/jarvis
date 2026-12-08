"""faster-whisper adapter (ticket P-02), against a stand-in for `WhisperModel`.

No model, GPU or faster-whisper install needed: the real model is exercised by
`test_faster_whisper_model.py` (marker `model`, run by hand).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from jarvis.backends import BackendMissingError
from jarvis.backends.faster_whisper import FasterWhisperTranscriber
from jarvis.shared.config import STTSettings
from jarvis.shared.engines import (
    AudioChunk,
    EngineUnavailableError,
    Transcriber,
    UnsupportedLanguageError,
)

SECRET = "mon code PIN est 4321"  # stands for anything personal the family says


def speech(seconds: float = 1.0) -> AudioChunk:
    t = np.arange(int(16_000 * seconds)) / 16_000
    return AudioChunk((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 16_000)


def segment(text: str, avg_logprob: float = -0.1, tokens: int = 5) -> SimpleNamespace:
    return SimpleNamespace(text=text, avg_logprob=avg_logprob, tokens=list(range(tokens)))


class FakeWhisperModel:
    """Shaped like `faster_whisper.WhisperModel`: lazy segments, language probabilities."""

    supported_languages = ("en", "fr", "nl", "de")

    def __init__(
        self,
        segments: Sequence[SimpleNamespace] = (segment(" Bonjour"), segment(" Jarvis.")),
        *,
        language_probs: Sequence[tuple[str, float]] = (("fr", 0.9), ("en", 0.1)),
        fail_with: Exception | None = None,
    ) -> None:
        self.segments = list(segments)
        self.language_probs = list(language_probs)
        self.fail_with = fail_with
        self.calls: list[dict[str, Any]] = []
        self.detections = 0
        self.threads: set[str] = set()

    def transcribe(self, audio: np.ndarray, **options: Any) -> tuple[Any, Any]:
        self.threads.add(threading.current_thread().name)
        self.calls.append(options)
        if self.fail_with is not None:
            raise self.fail_with

        def lazy() -> Any:  # faster-whisper decodes while the generator is consumed
            yield from self.segments

        info = SimpleNamespace(language=options["language"], duration=len(audio) / 16_000)
        return lazy(), info

    def detect_language(self, audio: np.ndarray, **options: Any) -> tuple[str, float, list[Any]]:
        self.detections += 1
        best = max(self.language_probs, key=lambda p: p[1])
        return best[0], best[1], self.language_probs


class Loader:
    """Stands for `WhisperModel(...)`: records each attempt, can fail on a device."""

    def __init__(self, model: FakeWhisperModel | None = None, *, broken: Sequence[str] = ()):
        self.model = model or FakeWhisperModel()
        self.broken = set(broken)
        self.attempts: list[tuple[str, str]] = []

    def __call__(
        self, name: str, *, device: str, compute_type: str, download_root: str | None
    ) -> FakeWhisperModel:
        self.attempts.append((device, compute_type))
        if device in self.broken:
            raise RuntimeError(f"Library cublas64_12.dll is not found ({device})")
        return self.model


def load(
    loader: Loader,
    hardware: str = "nvidia-cuda",
    prompts: dict[str, str] | None = None,
    **settings: Any,
) -> FasterWhisperTranscriber:
    return FasterWhisperTranscriber.load(
        STTSettings(**settings),
        hardware=hardware,  # type: ignore[arg-type]
        load_model=loader,
        prompts=prompts,
    )


# --- Contract --------------------------------------------------------------------------------


def test_follows_the_transcriber_contract() -> None:
    assert isinstance(load(Loader()), Transcriber)


async def test_transcribes_with_the_single_enabled_language_without_detection() -> None:
    model = FakeWhisperModel()
    transcriber = load(Loader(model))
    model.calls.clear()  # forget the warm-up

    transcript = await transcriber.transcribe(speech(2.0), ["fr"])

    assert transcript.text == "Bonjour Jarvis."
    assert transcript.lang == "fr"
    assert transcript.duration_s == pytest.approx(2.0)
    assert 0.8 < transcript.confidence <= 1.0  # exp(-0.1)
    assert model.detections == 0
    assert model.calls[0]["language"] == "fr"


async def test_detection_is_restricted_to_the_enabled_languages() -> None:
    # Whisper hesitates and prefers English, but the household speaks French and Dutch.
    model = FakeWhisperModel(language_probs=[("en", 0.6), ("fr", 0.3), ("nl", 0.1)])
    transcriber = load(Loader(model))
    model.calls.clear()

    transcript = await transcriber.transcribe(speech(), ["nl", "fr"])

    assert transcript.lang == "fr"
    assert model.calls[0]["language"] == "fr"
    assert model.detections == 1


@pytest.mark.parametrize("samples", [np.zeros(0, np.float32), np.zeros(16_000, np.float32)])
async def test_silence_and_empty_audio_give_empty_text_without_running_the_model(
    samples: np.ndarray,
) -> None:
    model = FakeWhisperModel()
    transcriber = load(Loader(model))
    model.calls.clear()

    transcript = await transcriber.transcribe(AudioChunk(samples, 16_000), ["fr", "en"])

    assert (transcript.text, transcript.confidence, transcript.lang) == ("", 0.0, "fr")
    assert model.calls == [] and model.detections == 0


async def test_no_speech_found_by_the_model_gives_empty_text() -> None:
    # The voice activity filter dropped everything: no segment at all.
    transcriber = load(Loader(FakeWhisperModel(segments=[])))
    transcript = await transcriber.transcribe(speech(), ["fr"])
    assert (transcript.text, transcript.confidence) == ("", 0.0)


async def test_confidence_stays_within_bounds() -> None:
    sure = load(Loader(FakeWhisperModel([segment(" Oui.", avg_logprob=0.2)])))
    unsure = load(Loader(FakeWhisperModel([segment(" Euh", avg_logprob=-40.0)])))
    assert (await sure.transcribe(speech(), ["fr"])).confidence == 1.0
    assert 0.0 <= (await unsure.transcribe(speech(), ["fr"])).confidence < 0.01


async def test_confidence_weighs_segments_by_their_length() -> None:
    model = FakeWhisperModel(
        [segment(" Un long passage clair", -0.1, tokens=30), segment(" hm", -3.0, tokens=1)]
    )
    transcript = await load(Loader(model)).transcribe(speech(), ["fr"])
    assert transcript.confidence == pytest.approx(np.exp((-0.1 * 30 - 3.0) / 31))


@pytest.mark.parametrize(
    ("audio", "languages", "match"),
    [
        (AudioChunk(np.zeros(4_800, np.float32), 48_000), ["fr"], "16000 Hz"),
        (speech(), [], "language"),
    ],
)
async def test_invalid_input_is_rejected(
    audio: AudioChunk, languages: list[str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        await load(Loader()).transcribe(audio, languages)


async def test_a_language_whisper_does_not_know_is_rejected() -> None:
    with pytest.raises(UnsupportedLanguageError, match="'xx'"):
        await load(Loader()).transcribe(speech(), ["fr", "xx"])


async def test_whisper_options_guard_against_invented_text() -> None:
    model = FakeWhisperModel()
    transcriber = load(Loader(model), beam_size=3)
    model.calls.clear()

    await transcriber.transcribe(speech(), ["fr"])

    options = model.calls[0]
    assert options["vad_filter"] is True  # silence never reaches the decoder
    assert options["condition_on_previous_text"] is False  # no looping on its own output
    assert options["beam_size"] == 3


async def test_runs_off_the_event_loop() -> None:
    # The model takes ~0.2 s: the event loop (keyboard, audio, network) must keep running.
    model = FakeWhisperModel()
    transcriber = load(Loader(model))
    model.threads.clear()

    await transcriber.transcribe(speech(), ["fr"])

    assert model.threads and threading.main_thread().name not in model.threads


async def test_concurrent_calls_are_serialised() -> None:
    inside, overlaps = 0, 0
    model = FakeWhisperModel()
    original = model.transcribe

    def slow(audio: np.ndarray, **options: Any) -> tuple[Any, Any]:
        nonlocal inside, overlaps
        inside += 1
        overlaps = max(overlaps, inside)
        threading.Event().wait(0.02)
        inside -= 1
        return original(audio, **options)

    model.transcribe = slow  # type: ignore[method-assign]
    transcriber = load(Loader(model))
    await asyncio.gather(*(transcriber.transcribe(speech(), ["fr"]) for _ in range(4)))
    assert overlaps == 1


async def test_a_model_failure_is_reported_as_engine_unavailable() -> None:
    model = FakeWhisperModel()
    transcriber = load(Loader(model))
    model.fail_with = RuntimeError("CUDA failed with error out of memory")
    with pytest.raises(EngineUnavailableError, match="out of memory"):
        await transcriber.transcribe(speech(), ["fr"])


# --- Loading and CPU fallback ----------------------------------------------------------------


def test_loads_on_the_gpu_with_the_configured_compute_type() -> None:
    loader = Loader()
    transcriber = load(loader, compute_type="float16")
    assert loader.attempts == [("cuda", "float16")]
    assert transcriber.device == "cuda"


def test_warm_up_runs_the_model_once_at_load() -> None:
    # The first CUDA call is slow, and that is also where a missing cuBLAS shows up.
    model = FakeWhisperModel()
    load(Loader(model))
    assert len(model.calls) == 1 and model.calls[0]["vad_filter"] is False


def test_falls_back_to_the_cpu_with_a_warning_when_cuda_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    loader = Loader(broken=["cuda"])

    transcriber = load(loader)

    assert loader.attempts == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert transcriber.device == "cpu"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "CPU" in warnings[0].getMessage() and "cublas64_12" in warnings[0].getMessage()
    assert "--extra cuda" in warnings[0].getMessage()  # how to fix it


def test_a_cuda_failure_at_warm_up_also_falls_back() -> None:
    class GpuModel(FakeWhisperModel):
        pass

    gpu = GpuModel(fail_with=RuntimeError("Library cublas64_12.dll is not found"))
    cpu = FakeWhisperModel()

    def loader(name: str, *, device: str, compute_type: str, download_root: str | None) -> Any:
        return gpu if device == "cuda" else cpu

    transcriber = FasterWhisperTranscriber.load(
        STTSettings(), hardware="nvidia-cuda", load_model=loader
    )
    assert transcriber.device == "cpu"


@pytest.mark.parametrize("hardware", ["cpu", "amd-rocm", "apple-metal", "vulkan"])
def test_other_hardware_goes_straight_to_the_cpu(hardware: str) -> None:
    loader = Loader()
    transcriber = load(loader, hardware=hardware, cpu_compute_type="float32")
    assert loader.attempts == [("cpu", "float32")]
    assert transcriber.device == "cpu"


def test_failing_everywhere_raises_engine_unavailable() -> None:
    with pytest.raises(EngineUnavailableError, match="CPU"):
        load(Loader(broken=["cuda", "cpu"]))


def test_missing_package_is_not_hidden_by_the_fallback() -> None:
    def loader(name: str, *, device: str, compute_type: str, download_root: str | None) -> Any:
        raise BackendMissingError("faster-whisper is not installed")

    with pytest.raises(BackendMissingError):
        FasterWhisperTranscriber.load(STTSettings(), hardware="nvidia-cuda", load_model=loader)


def test_model_name_and_folder_come_from_config() -> None:
    seen: dict[str, Any] = {}

    def loader(name: str, *, device: str, compute_type: str, download_root: str | None) -> Any:
        seen.update(name=name, download_root=download_root)
        return FakeWhisperModel()

    FasterWhisperTranscriber.load(
        STTSettings(model="small", model_dir="D:/models"), hardware="cpu", load_model=loader
    )
    assert seen == {"name": "small", "download_root": "D:/models"}


# --- Logs ------------------------------------------------------------------------------------


async def test_latency_is_logged_but_never_the_text(caplog: pytest.LogCaptureFixture) -> None:
    transcriber = load(Loader(FakeWhisperModel([segment(" " + SECRET)])))
    caplog.set_level(logging.DEBUG)

    transcript = await transcriber.transcribe(speech(5.0), ["fr"])

    assert transcript.text == SECRET
    (record,) = [r for r in caplog.records if "transcribed" in r.getMessage()]
    assert record.levelno == logging.INFO
    assert record.audio_s == pytest.approx(5.0)  # type: ignore[attr-defined]
    assert record.stt_ms >= 0  # type: ignore[attr-defined]
    assert record.device == "cuda" and record.lang == "fr"  # type: ignore[attr-defined]
    for r in caplog.records:
        # Text fields only: timestamps, thread ids and timings may hold these digits by chance.
        texts = [r.getMessage(), *(v for v in vars(r).values() if isinstance(v, str))]
        assert not any("4321" in text for text in texts)


# --- Vocabulary (M1-05) -------------------------------------------------------------------


async def test_the_language_prompt_starts_every_decoding() -> None:
    # Without it Whisper heard "Bonjour Jarvie" 9 times out of 10 (M1-05).
    model = FakeWhisperModel(language_probs=[("nl", 0.7), ("fr", 0.3)])
    prompts = {"fr": "Bonjour Jarvis.", "nl": "Hallo Jarvis."}
    transcriber = load(Loader(model), prompts=prompts)
    assert model.calls[0].get("initial_prompt") is None  # the warm-up
    model.calls.clear()

    await transcriber.transcribe(speech(), ["fr"])
    await transcriber.transcribe(speech(), ["fr", "nl"])  # detected: Dutch

    assert [call["initial_prompt"] for call in model.calls] == ["Bonjour Jarvis.", "Hallo Jarvis."]
    assert all("hotwords" not in call for call in model.calls)  # they broke "Efface…"


@pytest.mark.parametrize("prompts", [{"nl": "Hallo Jarvis."}, {"fr": "  "}])
async def test_no_prompt_for_a_language_without_one(prompts: dict[str, str]) -> None:
    model = FakeWhisperModel()
    transcriber = load(Loader(model), prompts=prompts)
    model.calls.clear()

    await transcriber.transcribe(speech(), ["fr"])

    assert model.calls[0]["initial_prompt"] is None
