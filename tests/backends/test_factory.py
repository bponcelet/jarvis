"""Engine selection from configuration (ticket P-02)."""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.backends import factory, faster_whisper
from jarvis.backends.fake import FakeTranscriber
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import EngineUnavailableError

from .test_faster_whisper import FakeWhisperModel


def config(**stt: Any) -> JarvisConfig:
    return JarvisConfig(llm={"model": "test"}, hardware="nvidia-cuda", stt=stt)  # type: ignore[arg-type]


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
