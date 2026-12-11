"""WeSpeaker's ECAPA-TDNN front end and encoder, without the model (ticket M3-02)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jarvis.backends.wespeaker_onnx import FRAME_LENGTH, WespeakerEncoder, fbank
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import AudioChunk, EngineUnavailableError
from tests.backends.wespeaker_signal import reference_signal

REFERENCE = Path(__file__).with_name("references") / "wespeaker_fbank_reference.npy"
# torchaudio computes in float32, this front end in float64: log-mel values up to ~14
# differ by at most 5.4e-4 (7e-6 on average) on the reference signal.
TOLERANCE = 2e-3


def test_the_features_match_wespeaker_s_own_front_end() -> None:
    # The reference was computed once by torchaudio's kaldi.fbank, called as WeSpeaker's
    # infer_onnx.py calls it, from the same generated signal (no recording).
    reference = np.load(REFERENCE)
    features = fbank(reference_signal())
    assert features.shape == reference.shape == (124, 80)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features, reference, rtol=0, atol=TOLERANCE)


def test_audio_shorter_than_a_frame_is_refused() -> None:
    with pytest.raises(ValueError, match="25 ms"):
        fbank(np.zeros(FRAME_LENGTH - 1, np.float32))
    assert fbank(np.ones(FRAME_LENGTH, np.float32)).shape == (1, 80)


class Session:
    """Stands for the ONNX session: remembers the features, answers a fixed vector."""

    def __init__(self, answer: Any = None, fail: bool = False) -> None:
        self.answer = np.arange(1, 193, dtype=np.float32)[None, :] if answer is None else answer
        self.fail = fail
        self.feeds: list[dict[str, Any]] = []

    def run(self, outputs: None, feeds: dict[str, Any]) -> list[Any]:
        if self.fail:
            raise RuntimeError("onnx failed")
        self.feeds.append(feeds)
        return [self.answer]


async def test_the_embedding_is_unit_length_from_the_model_s_features() -> None:
    session = Session()
    encoder = WespeakerEncoder(session)
    vector = await encoder.embed(AudioChunk(reference_signal(), 16_000))
    assert vector.shape == (192,) and vector.dtype == np.float32
    assert np.isclose(np.linalg.norm(vector), 1.0)
    (feeds,) = session.feeds
    assert set(feeds) == {"feats"} and feeds["feats"].shape == (1, 124, 80)


async def test_only_the_last_max_seconds_are_embedded() -> None:
    session = Session()
    encoder = WespeakerEncoder(session, max_seconds=2.0)
    long = np.tile(reference_signal(), 24)  # about 30 s
    await encoder.embed(AudioChunk(long, 16_000))
    assert session.feeds[0]["feats"].shape == (1, 198, 80)  # 2 s: 1 + (32000 - 400) // 160
    np.testing.assert_allclose(
        session.feeds[0]["feats"][0], fbank(long[-32_000:]), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize(
    ("audio", "error"),
    [
        (AudioChunk(np.zeros(0, np.float32), 16_000), ValueError),
        (AudioChunk(np.zeros(16_000, np.float32), 48_000), ValueError),
    ],
)
async def test_empty_audio_or_another_rate_is_refused(audio: AudioChunk, error: type) -> None:
    with pytest.raises(error):
        await WespeakerEncoder(Session()).embed(audio)


@pytest.mark.parametrize(
    "session",
    [Session(fail=True), Session(answer=np.zeros((1, 192), np.float32))],
    ids=["fails", "empty"],
)
async def test_a_model_that_fails_is_unavailable(session: Session) -> None:
    with pytest.raises(EngineUnavailableError):
        await WespeakerEncoder(session).embed(AudioChunk(reference_signal(), 16_000))


def test_a_file_that_is_not_the_pinned_model_is_refused(tmp_path: Path) -> None:
    other = tmp_path / "voxceleb_ECAPA512.onnx"
    other.write_bytes(b"not the model")
    with pytest.raises(EngineUnavailableError, match="sha256"):
        WespeakerEncoder.load(SpeakerIdSettings(), fetch=lambda: str(other))


def test_a_download_that_fails_is_unavailable() -> None:
    def offline() -> str:
        raise OSError("no network")

    with pytest.raises(EngineUnavailableError, match="no network"):
        WespeakerEncoder.load(SpeakerIdSettings(), fetch=offline)


def test_the_backend_never_imports_torch() -> None:
    code = (
        "import sys, jarvis.backends.wespeaker_onnx as w, numpy as np\n"
        "w.fbank(np.ones(16000, np.float32))\n"
        "assert not any(m == 'torch' or m.startswith('torch.') for m in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_old_backend_name_still_reads() -> None:
    assert SpeakerIdSettings(backend="ecapa-onnx").backend == "wespeaker-onnx"  # type: ignore[arg-type]


def test_a_vector_of_another_size_is_refused() -> None:
    class Wide:
        def run(self, outputs: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [np.ones((1, 256), np.float32)]

    encoder = WespeakerEncoder(Wide())  # type: ignore[arg-type]
    with pytest.raises(EngineUnavailableError, match="256 values, not 192"):
        encoder.embed_now(np.ones(16_000, np.float32))
