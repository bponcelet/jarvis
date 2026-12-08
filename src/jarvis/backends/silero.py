"""Voice activity detection with Silero VAD, frame by frame (ticket M1-06).

The model is the one faster-whisper ships (`silero_vad_v6.onnx`, MIT), already used to
split speech for incremental transcription: no new download or dependency. It runs with
onnxruntime on the CPU, one 32 ms frame at a time, about 0.1 ms per frame on the dev
laptop, keeping its recurrent state and the end of the previous frame between calls, as
the batch version in faster-whisper does (same probabilities, checked on synthesized
speech).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from jarvis.backends import BackendMissingError
from jarvis.shared.engines import AudioArray

FRAME_SAMPLES = 512  # 32 ms at 16 kHz, the window Silero was trained on
CONTEXT_SAMPLES = 64  # the end of the previous frame, given with each frame
STATE_SHAPE = (1, 1, 128)
INSTALL_HINT = "uv sync --extra voice"


class OnnxSession(Protocol):
    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]: ...


class SileroVoiceActivityDetector:
    """`VoiceActivityDetector` backed by Silero VAD. Create it with `load`."""

    frame_samples = FRAME_SAMPLES

    def __init__(self, session: OnnxSession) -> None:
        self._session = session
        self._h = np.zeros(STATE_SHAPE, np.float32)
        self._c = np.zeros(STATE_SHAPE, np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, np.float32)

    @classmethod
    def load(cls) -> SileroVoiceActivityDetector:
        """Open the model bundled with faster-whisper. Fast (a 2 MB file, no download)."""
        try:
            import onnxruntime
            from faster_whisper.utils import get_assets_path
        except ImportError as exc:
            raise BackendMissingError(
                f"Silero VAD comes with faster-whisper: run `{INSTALL_HINT}`"
            ) from exc
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 4
        session = onnxruntime.InferenceSession(
            f"{get_assets_path()}/silero_vad_v6.onnx",
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )
        return cls(session)

    def probability(self, frame: AudioArray) -> float:
        if len(frame) != FRAME_SAMPLES:
            raise ValueError(f"expected {FRAME_SAMPLES} samples, got {len(frame)}")
        window = np.concatenate([self._context, frame]).astype(np.float32, copy=False)[None]
        output, self._h, self._c = self._session.run(
            None, {"input": window, "h": self._h, "c": self._c}
        )
        self._context = np.array(frame[-CONTEXT_SAMPLES:], np.float32)
        return float(np.asarray(output).reshape(-1)[0])

    def reset(self) -> None:
        self._h = np.zeros(STATE_SHAPE, np.float32)
        self._c = np.zeros(STATE_SHAPE, np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, np.float32)
