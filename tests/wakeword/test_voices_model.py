"""The unseen test voices are really unseen (ticket M1-07). Needs Kokoro's voice files.

`uv run pytest -m model tests/wakeword/test_voices_model.py`. Not run in CI.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.wakeword.synthetic import TEST_VOICES, TRAIN_VOICES, VOICES

pytestmark = pytest.mark.model
hub = pytest.importorskip("huggingface_hub", reason="needs the voice extra")

REPOSITORY = "onnx-community/Kokoro-82M-v1.0-ONNX"


def test_no_test_voice_has_a_twin_among_the_training_voices() -> None:
    tables = {
        voice: np.fromfile(hub.hf_hub_download(REPOSITORY, f"voices/{voice}.bin"), np.float32)
        for voice in VOICES
    }
    for test in TEST_VOICES:
        closest = max(
            (float(np.corrcoef(tables[test], tables[train])[0, 1]), train) for train in TRAIN_VOICES
        )
        assert closest[0] < 0.85, f"{test} is close to {closest[1]} ({closest[0]:.2f})"
