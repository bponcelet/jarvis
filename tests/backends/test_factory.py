"""Engine selection from configuration (ticket P-02)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.backends import factory, faster_whisper, silero
from jarvis.backends.fake import (
    FakeEmbedder,
    FakeLLM,
    FakeSynthesizer,
    FakeTranscriber,
    FakeVoiceActivityDetector,
)
from jarvis.backends.openai_compatible import OpenAICompatibleLLM
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.engines import EngineUnavailableError

from .test_faster_whisper import FakeWhisperModel


def config(
    llm: dict[str, Any] | None = None, assistant_name: str = "Jarvis", **stt: Any
) -> JarvisConfig:
    llm = {"model": "test", **(llm or {})}
    return JarvisConfig(
        llm=llm,  # type: ignore[arg-type]
        hardware="nvidia-cuda",
        stt=stt,  # type: ignore[arg-type]
        assistant_name=assistant_name,
    )


def test_fake_backend() -> None:
    assert isinstance(factory.make_transcriber(config(backend="fake")), FakeTranscriber)


@pytest.mark.parametrize("name", ["Jarvis", "Nestor"])
def test_the_transcriber_is_given_the_assistant_name(name: str) -> None:
    # Whisper heard "Bonjour Jarvie" without it (M1-05); any name works by configuration.
    transcriber = factory.make_transcriber(config(backend="fake", assistant_name=name))
    assert isinstance(transcriber, FakeTranscriber)
    assert transcriber.prompts == {"fr": f"Bonjour {name}."}


def test_each_language_gets_its_own_sentence_and_only_its_own() -> None:
    # No German sentence yet: a French one would push Whisper towards French.
    cfg = JarvisConfig(llm={"model": "test"}, stt={"backend": "fake"}, languages=["fr", "en", "de"])  # type: ignore[arg-type]
    transcriber = factory.make_transcriber(cfg)
    assert isinstance(transcriber, FakeTranscriber)
    assert transcriber.prompts == {"fr": "Bonjour Jarvis.", "en": "Hello Jarvis."}


def test_a_blank_name_gives_no_sentence() -> None:
    transcriber = factory.make_transcriber(config(backend="fake", assistant_name="  "))
    assert isinstance(transcriber, FakeTranscriber)
    assert transcriber.prompts == {}


def test_faster_whisper_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def loader(name: str, *, device: str, compute_type: str, download_root: str | None) -> Any:
        attempts.append(device)
        return FakeWhisperModel()

    monkeypatch.setattr(faster_whisper, "load_whisper_model", loader)
    transcriber = factory.make_transcriber(
        config(backend="faster-whisper", assistant_name="Nestor")
    )

    assert isinstance(transcriber, faster_whisper.FasterWhisperTranscriber)
    assert attempts == ["cuda"]  # hardware comes from the top of the configuration
    assert transcriber.prompts == {"fr": "Bonjour Nestor."}


def test_whisper_cpp_is_not_there_yet() -> None:
    with pytest.raises(EngineUnavailableError, match=r"whisper\.cpp.*not implemented"):
        factory.make_transcriber(config(backend="whisper.cpp"))


def test_fake_llm() -> None:
    assert isinstance(factory.make_llm(config({"backend": "fake"})), FakeLLM)


def test_openai_compatible_llm_uses_the_configured_model() -> None:
    llm = factory.make_llm(config({"model": "mistral-small3.2:24b"}))
    assert isinstance(llm, OpenAICompatibleLLM)
    assert llm.model == "mistral-small3.2:24b"


def test_fake_synthesizer() -> None:
    cfg = JarvisConfig(llm={"model": "test"}, tts={"backend": "fake"})  # type: ignore[arg-type]
    assert isinstance(factory.make_synthesizer(cfg), FakeSynthesizer)


def test_fake_voice_activity_detector() -> None:
    cfg = JarvisConfig(llm={"model": "test"}, audio={"vad": "fake"})  # type: ignore[arg-type]
    assert isinstance(factory.make_voice_activity_detector(cfg), FakeVoiceActivityDetector)


def test_silero_voice_activity_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = object()
    monkeypatch.setattr(silero.SileroVoiceActivityDetector, "load", classmethod(lambda cls: loaded))
    cfg = JarvisConfig(llm={"model": "test"})
    assert factory.make_voice_activity_detector(cfg) is loaded


def test_no_wake_word_unless_enabled() -> None:
    cfg = JarvisConfig(llm={"model": "test"}, audio={"mode": "voice"})  # type: ignore[arg-type]
    assert factory.make_wake_word_detector(cfg) is None


def test_a_missing_wake_word_model_says_how_to_make_it(tmp_path: Path) -> None:
    cfg = JarvisConfig(
        llm={"model": "test"},  # type: ignore[arg-type]
        audio={"mode": "voice"},  # type: ignore[arg-type]
        wake_word={"enabled": True, "model_path": str(tmp_path / "none.npz")},  # type: ignore[arg-type]
    )
    with pytest.raises(EngineUnavailableError, match=r"python -m jarvis.wakeword train"):
        factory.make_wake_word_detector(cfg)


async def test_the_embedder_loads_at_its_first_use(monkeypatch: pytest.MonkeyPatch) -> None:
    # M2-01: with no more tools than the budget, nothing is chosen and the model never loads.
    from jarvis.backends import onnx_embedder

    loads: list[object] = []

    def load(settings: object) -> FakeEmbedder:
        loads.append(settings)
        return FakeEmbedder()

    monkeypatch.setattr(onnx_embedder.OnnxEmbedder, "load", load)
    embedder = factory.make_embedder(JarvisConfig(llm=LLMSettings(model="m")))
    assert embedder is not None and loads == []
    rows = await embedder.embed(["a", "b"], "query")
    await embedder.embed(["c"], "passage")
    assert rows.shape[0] == 2 and len(loads) == 1


async def test_an_embedder_that_cannot_load_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review of M2-01: offline and without the model, each turn would try a download.
    from jarvis.backends import onnx_embedder

    loads: list[object] = []

    def load(settings: object) -> FakeEmbedder:
        loads.append(settings)
        raise EngineUnavailableError("no network")

    monkeypatch.setattr(onnx_embedder.OnnxEmbedder, "load", load)
    embedder = factory.make_embedder(JarvisConfig(llm=LLMSettings(model="m")))
    assert embedder is not None
    for _ in range(3):
        with pytest.raises(EngineUnavailableError):
            await embedder.embed(["a"], "query")
    assert len(loads) == 1


def test_no_embedder_when_off() -> None:
    config = JarvisConfig(llm=LLMSettings(model="m"), tools={"embedder": "none"})  # type: ignore[arg-type]
    assert factory.make_embedder(config) is None
