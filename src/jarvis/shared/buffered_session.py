"""Transcription session that waits for the end of the utterance (ADR 0009).

The fallback for engines without an incremental path (the fake engine, whisper.cpp
for now): it keeps the audio in memory and calls `transcribe` once, at `finish`.
Latency is that of a whole-utterance transcription.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioArray,
    AudioChunk,
    Transcript,
    require_capture_rate,
)


class _Transcribes(Protocol):
    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript: ...


class BufferedSession:
    """`TranscriptionSession` that transcribes everything at `finish`."""

    def __init__(self, transcriber: _Transcribes, languages: Sequence[str]) -> None:
        if not languages:
            raise ValueError("at least one language must be enabled")
        self._transcriber = transcriber
        self._languages = tuple(languages)
        self._blocks: list[AudioArray] = []
        self._samples = 0
        self._closed = False

    @property
    def buffered_s(self) -> float:
        """Audio held in memory, in seconds."""
        return self._samples / CAPTURE_SAMPLE_RATE

    def feed(self, audio: AudioChunk) -> None:
        self._check_open()
        require_capture_rate(audio)
        self._blocks.append(audio.samples.copy())
        self._samples += len(audio.samples)

    def partial(self) -> str:
        return ""

    async def finish(self) -> Transcript:
        self._check_open()
        self._closed = True
        samples = np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
        self._drop()
        return await self._transcriber.transcribe(
            AudioChunk(samples, CAPTURE_SAMPLE_RATE), self._languages
        )

    async def cancel(self) -> None:
        self._closed = True
        self._drop()

    def _drop(self) -> None:
        self._blocks = []
        self._samples = 0

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the transcription session is closed")
