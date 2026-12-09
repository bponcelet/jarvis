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


def _write_training_data(data: Path) -> None:
    from jarvis.wakeword.synthetic import TEST_VOICES, Examples

    rng = np.random.default_rng(0)
    speakers = np.array(["af_alloy", "am_adam", TEST_VOICES[0], TEST_VOICES[1]] * 10)
    for kind in ("positives", "negatives"):
        windows = rng.standard_normal((len(speakers), 16, 96)).astype(np.float16)
        Examples(windows, speakers).save(data / f"synthetic-{kind}.npz")
    # One 20-embedding clip per fold, its values the fold: where each clip went is visible.
    for name in ("full", "spontaneous", "scripted-trial"):
        folds = np.arange(10, dtype=np.int8)
        embeddings = np.repeat(folds.astype(np.float16), 20)[:, None] * np.ones(96, np.float16)
        starts = np.arange(10, dtype=np.int64) * 20
        Negatives(embeddings, starts, folds, np.zeros(10, np.bool_)).save(
            data / f"common-voice-{name}.npz"
        )


def test_training_uses_each_fold_for_its_purpose(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis.wakeword import evaluate

    _write_training_data(data)
    seen: dict[str, Any] = {"sampled": []}
    sampler = Negatives.sampler

    def sample(self: Negatives, folds: set[int], rng: np.random.Generator) -> Any:
        seen["sampled"].append(set(folds))
        return sampler(self, folds, rng)

    def choose(streams: list[np.ndarray]) -> evaluate.Choice:
        seen["validation"] = len(streams)
        return evaluate.Choice(0.5, 0.0, met=True)

    def measure(score: Any, positives: np.ndarray, test: list[np.ndarray], t: float) -> Any:
        seen["test"] = sorted({float(clip[0, 0]) for clip in test})
        seen["positives"] = len(positives)
        return evaluate.Result(t, 1.0, 0.0, 1.0)

    monkeypatch.setattr(Negatives, "sampler", sample)
    monkeypatch.setattr(evaluate, "choose_threshold", choose)
    monkeypatch.setattr(evaluate, "measure", measure)

    code = cli._train(steps=2, seed=1, out=data / "model.npz", datasets=["full", "spontaneous"])

    assert code == 0
    assert seen["sampled"] == [set(range(7))] * 2  # trial files are not read
    assert seen["validation"] == 2  # fold 7 of each dataset
    assert seen["test"] == [8.0, 9.0]
    assert seen["positives"] == 20  # the test voices only


def test_training_needs_the_named_datasets(data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_training_data(data)

    code = cli._train(steps=2, seed=1, out=data / "model.npz", datasets=["missing"])

    assert code == 2
    assert "common-voice-missing.npz" in capsys.readouterr().err


def test_a_threshold_that_missed_its_target_is_reported(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from jarvis.wakeword import evaluate

    _write_training_data(data)
    monkeypatch.setattr(
        evaluate, "choose_threshold", lambda streams: evaluate.Choice(0.9999, 3.2, met=False)
    )

    cli._train(steps=2, seed=1, out=data / "model.npz", datasets=["full"])

    out = capsys.readouterr().out
    assert "3.20 false wakes per hour on validation" in out
    assert "target 0.5 NOT met" in out
