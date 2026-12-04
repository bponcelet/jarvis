"""Buffered transcription session (ADR 0009): fallback for engines without an incremental path."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from jarvis.backends.fake import FakeTranscriber
from jarvis.shared.buffered_session import BufferedSession
from jarvis.shared.engines import AudioChunk, Transcript


class CountingTranscriber(FakeTranscriber):
    def __init__(self) -> None:
        super().__init__(text="bonjour")
        self.audio: list[AudioChunk] = []

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        self.audio.append(audio)
        return await super().transcribe(audio, languages)


def block(value: float, frames: int = 320) -> AudioChunk:
    return AudioChunk(np.full(frames, value, np.float32), 16_000)


async def test_finish_transcribes_everything_fed_in_one_call() -> None:
    transcriber = CountingTranscriber()
    session = BufferedSession(transcriber, ["fr", "nl"])
    session.feed(block(0.1))
    session.feed(block(0.2, frames=17))
    session.feed(block(0.3))

    transcript = await session.finish()

    assert transcript.text == "bonjour" and transcript.lang == "fr"
    (audio,) = transcriber.audio
    assert len(audio.samples) == 320 + 17 + 320
    assert audio.samples[0] == np.float32(0.1) and audio.samples[-1] == np.float32(0.3)
    assert session.partial() == ""  # nothing is known before the end


async def test_empty_session_gives_empty_text() -> None:
    transcript = await BufferedSession(FakeTranscriber(), ["fr"]).finish()
    assert (transcript.text, transcript.confidence, transcript.duration_s) == ("", 0.0, 0.0)


async def test_cancel_drops_the_audio_and_closes_the_session() -> None:
    transcriber = CountingTranscriber()
    session = BufferedSession(transcriber, ["fr"])
    session.feed(block(0.1))

    await session.cancel()
    await session.cancel()  # idempotent

    assert session.buffered_s == 0.0
    with pytest.raises(RuntimeError, match="closed"):
        session.feed(block(0.1))
    with pytest.raises(RuntimeError, match="closed"):
        await session.finish()
    assert transcriber.audio == []


async def test_a_finished_session_cannot_be_reused() -> None:
    session = BufferedSession(FakeTranscriber(), ["fr"])
    await session.finish()
    with pytest.raises(RuntimeError, match="closed"):
        session.feed(block(0.1))


def test_invalid_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="language"):
        BufferedSession(FakeTranscriber(), [])
    with pytest.raises(ValueError, match="16000 Hz"):
        BufferedSession(FakeTranscriber(), ["fr"]).feed(
            AudioChunk(np.zeros(480, np.float32), 48_000)
        )
