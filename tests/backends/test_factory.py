"""Engine selection from configuration (ticket P-02)."""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.backends import factory, faster_whisper
from jarvis.backends.fake import FakeLLM, FakeSynthesizer, FakeTranscriber
from jarvis.backends.openai_compatible import OpenAICompatibleLLM
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import EngineUnavailableError

from .test_faster_whisper import FakeWhisperModel


def config(llm: dict[str, Any] | None = None, **stt: Any) -> JarvisConfig:
    llm = {"model": "test", **(llm or {})}
    return JarvisConfig(llm=llm, hardware="nvidia-cuda", stt=stt)  # type: ignore[arg-type]


def test_fake_backend() -> None:
    assert isinstance(factory.make_transcriber(config(backend="fake")), FakeTranscriber)


def test_faster_whisper_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def loader(name: str, *, device: str, compute_type: str, download_root: str | None) -> Any:
        attempts.append(device)
        return FakeWhisperModel()

    monkeypatch.setattr(faster_whisper, "load_whisper_model", loader)
    transcriber = factory.make_transcriber(config(backend="faster-whisper"))

    assert isinstance(transcriber, faster_whisper.FasterWhisperTranscriber)
    assert attempts == ["cuda"]  # hardware comes from the top of the configuration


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
