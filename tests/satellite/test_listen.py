"""`jarvis listen` (ticket P-02): hold the key, speak, release, read the transcript and timing."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Sequence

import numpy as np
import pytest

from jarvis.backends.fake import FakeTranscriber
from jarvis.satellite.listen import run_listen, summarize
from jarvis.shared.config import AudioSettings
from jarvis.shared.engines import AudioChunk, Transcript

from .fakes import FakeInput, FakeKeys, device_table


class RecordingTranscriber(FakeTranscriber):
    def __init__(self) -> None:
        super().__init__(text="Quelle heure est-il ?")
        self.received: list[tuple[AudioChunk, list[str]]] = []

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        self.received.append((audio, list(languages)))
        return await super().transcribe(audio, languages)


async def test_listen_prints_each_transcript_with_its_timing() -> None:
    fake_input, keys, out = FakeInput(), FakeKeys(), io.StringIO()
    transcriber = RecordingTranscriber()
    settings = AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0)
    task = asyncio.ensure_future(
        run_listen(
            settings,
            device_table(),
            keys=keys,
            transcriber=transcriber,
            languages=["fr", "nl"],
            open_input=fake_input,
            out=out,
        )
    )
    await asyncio.sleep(0)
    assert fake_input.device is not None and fake_input.device.index == 5
    assert "ctrl_r" in out.getvalue()

    keys.press()
    await asyncio.sleep(0)
    for _ in range(50):  # 1 s at 48 kHz, 4 channels
        fake_input.feed(np.full((960, 4), 0.2, np.float32))
    await asyncio.sleep(0)
    keys.release()
    for _ in range(20):
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    ((audio, languages),) = transcriber.received
    assert audio.sample_rate == 16_000 and audio.duration_s == pytest.approx(1.0, abs=0.01)
    assert languages == ["fr", "nl"]
    printed = out.getvalue()
    assert "Quelle heure est-il ?" in printed
    assert "1.0 s" in printed and " ms" in printed and "[fr" in printed
    assert "median" in printed  # summary when the operator quits
    assert keys.stopped and fake_input.stream.closed


def test_summary_reports_the_median_of_five_second_utterances() -> None:
    timings = [(5.1, 210.0), (4.8, 250.0), (5.0, 230.0), (1.2, 90.0), (9.0, 400.0)]
    summary = summarize(timings)
    assert "5 utterances" in summary
    assert "230 ms" in summary  # median of the three 4-6 s utterances
    assert "< 300 ms" in summary  # the P-02 target


def test_summary_without_utterances() -> None:
    assert "no utterance" in summarize([])
