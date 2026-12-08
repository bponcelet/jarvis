"""`jarvis listen` (tickets P-02, P-02b): hold the key, speak, release, read the transcript.

The transcript is built while the key is held (ADR 0009); the time shown runs from the
end of speech to the final transcript.
"""

from __future__ import annotations

import asyncio
import io
import os
from collections.abc import Sequence

import numpy as np
import pytest

from jarvis.backends.fake import FakeTranscriber
from jarvis.satellite import listen
from jarvis.satellite.listen import run_listen, summarize
from jarvis.shared.config import AudioSettings
from jarvis.shared.engines import AudioChunk, Transcript, TranscriptionSession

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
    assert "1.0 s" in printed and " ms after the end of speech" in printed and "[fr" in printed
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


class LiveSession:
    """An incremental session whose partial text grows with the audio fed."""

    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.fed = 0

    def feed(self, audio: AudioChunk) -> None:
        self.fed += len(audio.samples)

    def partial(self) -> str:
        return "Quelle heure" if self.fed >= 8_000 else ""

    async def finish(self) -> Transcript:
        self.log.append("finish")
        return Transcript("Quelle heure est-il ?", "fr", 0.9, self.fed / 16_000)

    async def cancel(self) -> None:
        self.log.append("cancel")


class LiveTranscriber(FakeTranscriber):
    def __init__(self) -> None:
        super().__init__()
        self.log: list[str] = []
        self.sessions: list[LiveSession] = []

    def open_session(self, languages: Sequence[str]) -> TranscriptionSession:
        self.log.append(f"open {','.join(languages)}")
        self.sessions.append(LiveSession(self.log))
        return self.sessions[-1]


async def test_listen_streams_audio_to_a_session_and_shows_partial_text() -> None:
    fake_input, keys, out = FakeInput(), FakeKeys(), io.StringIO()
    transcriber = LiveTranscriber()
    settings = AudioSettings(host_api="wasapi", min_utterance_s=0.3, pre_roll_s=0.0)
    task = asyncio.ensure_future(
        run_listen(
            settings,
            device_table(),
            keys=keys,
            transcriber=transcriber,
            languages=["fr"],
            open_input=fake_input,
            out=out,
        )
    )
    await asyncio.sleep(0)

    keys.press()  # a tap: abandoned, its session cancelled
    await asyncio.sleep(0)
    fake_input.feed(np.full((960, 4), 0.2, np.float32))
    await asyncio.sleep(0)
    keys.release()
    await asyncio.sleep(0)

    keys.press()
    await asyncio.sleep(0)
    for _ in range(50):
        fake_input.feed(np.full((960, 4), 0.2, np.float32))
        await asyncio.sleep(0)
    await asyncio.sleep(0.35)  # min_utterance_s is measured on the real clock
    keys.release()
    for _ in range(20):
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert transcriber.log == ["open fr", "cancel", "open fr", "finish"]
    assert transcriber.sessions[1].fed == pytest.approx(16_000, abs=100)
    printed = out.getvalue()
    assert "Quelle heure" in printed.split("Quelle heure est-il ?")[0]  # partial, before final
    assert "ms after the end of speech" in printed


async def test_each_recording_is_finished_with_its_own_session() -> None:
    # The next press can start while the previous transcript is still being finished
    # (slow on the CPU fallback): sessions must not be mixed up or leaked.
    fake_input, keys, out = FakeInput(), FakeKeys(), io.StringIO()
    transcriber = LiveTranscriber()
    gate = asyncio.Event()
    finished: list[int] = []

    class SlowSession(LiveSession):
        async def finish(self) -> Transcript:
            await gate.wait()
            finished.append(transcriber.sessions.index(self))
            return await super().finish()

    def open_session(languages: Sequence[str]) -> TranscriptionSession:
        transcriber.log.append("open")
        transcriber.sessions.append(SlowSession(transcriber.log))
        return transcriber.sessions[-1]

    transcriber.open_session = open_session  # type: ignore[method-assign]
    settings = AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0)
    task = asyncio.ensure_future(
        run_listen(
            settings,
            device_table(),
            keys=keys,
            transcriber=transcriber,
            languages=["fr"],
            open_input=fake_input,
            out=out,
        )
    )
    await asyncio.sleep(0)

    async def utter(blocks: int, *, release: bool = True) -> None:
        keys.press()
        await asyncio.sleep(0)
        for _ in range(blocks):
            fake_input.feed(np.full((960, 4), 0.2, np.float32))
            await asyncio.sleep(0)
        if release:
            keys.release()
            await asyncio.sleep(0)

    await utter(10)  # session 0: its finish waits for the gate
    await utter(20)  # session 1, ended while session 0 is still finishing
    await utter(30, release=False)  # session 2, still recording
    gate.set()
    for _ in range(20):
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert finished == [0, 1]
    assert transcriber.log.count("cancel") == 1  # the unfinished session 2, at quit
    fed = [s.fed for s in transcriber.sessions]
    assert fed[0] < fed[1] < fed[2]


async def test_partial_text_fits_the_terminal_and_is_cleared_before_the_final(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Wider than the terminal, a line wraps and "\r" no longer overwrites it.
    monkeypatch.setattr(listen.shutil, "get_terminal_size", lambda *_: os.terminal_size((40, 20)))
    fake_input, keys, out = FakeInput(), FakeKeys(), io.StringIO()
    transcriber = LiveTranscriber()
    long_text = "Est-il vraiment nécessaire que la totalité de la phrase soit réécrite"
    monkeypatch.setattr(LiveSession, "partial", lambda self: long_text[: self.fed // 150])
    settings = AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0)
    task = asyncio.ensure_future(
        run_listen(
            settings,
            device_table(),
            keys=keys,
            transcriber=transcriber,
            languages=["fr"],
            open_input=fake_input,
            out=out,
        )
    )
    await asyncio.sleep(0)
    keys.press()
    await asyncio.sleep(0)
    for _ in range(40):
        fake_input.feed(np.full((960, 4), 0.2, np.float32))
        await asyncio.sleep(0)
    keys.release()
    for _ in range(20):
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    live_part = out.getvalue().partition("ms after the end of speech")[0]
    *rewrites, cleared, final = live_part.split("\r")[1:]  # each rewrite of the line
    assert rewrites and all(len(line) < 40 for line in rewrites)
    assert rewrites[-1].startswith("...") and rewrites[-1].rstrip().endswith("réécrite")
    assert cleared.strip() == ""  # cleared before the final transcript is printed
    assert final.startswith("0.8 s ->")
