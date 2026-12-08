"""The wake-word command line (ticket M1-07): no network, no model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jarvis.wakeword import __main__ as cli
from jarvis.wakeword import common_voice
from jarvis.wakeword.common_voice import CommonVoiceError, Negatives


class _Embedder:
    def embed(self, audio: np.ndarray) -> np.ndarray:
        return np.zeros((0, 96), np.float32)


def _negatives() -> Negatives:
    return Negatives(
        np.zeros((20, 96), np.float16),
        np.array([0, 10], np.int64),
        np.array([1, 8], np.int8),
        np.array([False, True], np.bool_),
    )


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cli, "DATA", tmp_path)
    monkeypatch.setattr(common_voice, "check_decoder", lambda: None)
    monkeypatch.setenv("MDC_API_KEY", "test-key")
    return tmp_path


def test_a_kept_read_removes_its_parts(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def download(*args: Any, parts: Path | None = None, **kwargs: Any) -> Negatives:
        assert parts is not None
        parts.mkdir()
        (parts / "part-00000.npz").write_bytes(b"x")
        seen["parts"] = parts
        return _negatives()

    monkeypatch.setattr(common_voice, "download", download)

    assert cli._common_voice(_Embedder(), ["full"], limit=None, share=0.25) == 0  # type: ignore[arg-type]

    assert seen["parts"] == data / "common-voice-full.parts"
    assert (data / "common-voice-full.npz").exists()
    assert not seen["parts"].exists()


def test_a_failed_read_keeps_its_parts_to_resume(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def download(*args: Any, parts: Path | None = None, **kwargs: Any) -> Negatives:
        assert parts is not None
        parts.mkdir()
        (parts / "part-00000.npz").write_bytes(b"x")
        raise CommonVoiceError("download failed: ReadTimeout")

    monkeypatch.setattr(common_voice, "download", download)

    assert cli._common_voice(_Embedder(), ["full"], limit=None, share=0.25) == 1  # type: ignore[arg-type]

    assert (data / "common-voice-full.parts" / "part-00000.npz").exists()


def test_a_trial_saves_no_parts(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def download(*args: Any, parts: Path | None = None, **kwargs: Any) -> Negatives:
        seen["parts"] = parts
        return _negatives()

    monkeypatch.setattr(common_voice, "download", download)

    assert cli._common_voice(_Embedder(), ["full"], limit=5, share=1.0) == 0  # type: ignore[arg-type]

    assert seen["parts"] is None
