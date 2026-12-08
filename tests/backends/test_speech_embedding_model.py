"""The converted speech_embedding against Google's module (ticket M1-07).

`uv run pytest -m model tests/backends/test_speech_embedding_model.py -s`. Needs the model
written by `scripts/convert_speech_embedding.py`, with the reference embeddings it checked
against Google's module. Not run in CI.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.model
pytest.importorskip("onnxruntime", reason="needs the voice extra")

from jarvis.backends.speech_embedding import SpeechEmbedder  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "speech_embedding.onnx"
sys.path.insert(0, str(ROOT / "scripts"))
from convert_speech_embedding import check_signals, long_signal  # noqa: E402


@pytest.fixture(scope="module")
def embedder() -> SpeechEmbedder:
    if not MODEL.exists():
        pytest.skip("run scripts/convert_speech_embedding.py first")
    return SpeechEmbedder.load(str(MODEL))


def test_the_embeddings_are_google_s(embedder: SpeechEmbedder) -> None:
    expected = np.load(MODEL.with_suffix(".check.npz"))["embeddings"]
    got = np.concatenate([embedder.embed(signal) for signal in check_signals()])
    assert np.abs(got - expected).max() / np.abs(expected).max() < 1e-3


def test_one_embedding_every_80_ms_as_google_frames_it(embedder: SpeechEmbedder) -> None:
    expected = np.load(MODEL.with_suffix(".check.npz"))["long"]
    got = embedder.embed(long_signal())
    assert got.shape == expected.shape == (16, 96)
    assert np.abs(got - expected).max() / np.abs(expected).max() < 1e-3


def test_one_embedding_takes_a_few_milliseconds(embedder: SpeechEmbedder) -> None:
    window = check_signals()[1]
    embedder.embed(window)
    start = time.perf_counter()
    for _ in range(50):
        embedder.embed(window)
    per_embedding_ms = (time.perf_counter() - start) / 50 * 1000
    print(f"{per_embedding_ms:.2f} ms per embedding (one every 80 ms)")
    assert per_embedding_ms < 20
