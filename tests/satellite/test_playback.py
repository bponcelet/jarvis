"""Playback (ticket P-01): chunks at any rate, played at the device rate, stoppable for barge-in."""

import asyncio
from collections.abc import AsyncIterator

import numpy as np
import pytest

from jarvis.satellite.playback import Speaker
from jarvis.shared.engines import AudioChunk

from .fakes import FakeOutput, device_table

WASAPI_SPEAKERS = 4  # 48 kHz


def chunk(value: float, seconds: float, rate: int = 24_000) -> AudioChunk:
    return AudioChunk(np.full(int(rate * seconds), value, np.float32), rate)


async def drain(fake: FakeOutput, task: asyncio.Task[bool], frames: int = 480) -> np.ndarray:
    """Pull audio like a sound card until `task` (a play call) finishes."""
    pulled = []
    for _ in range(1000):
        await asyncio.sleep(0)
        pulled.append(fake.pull(frames))
        if task.done():
            break
    return np.concatenate(pulled)


async def test_chunks_play_in_order_at_the_device_rate() -> None:
    fake = FakeOutput()
    with Speaker(device_table().devices[WASAPI_SPEAKERS], open_output=fake) as speaker:
        assert fake.stream.started and fake.device is not None
        task = asyncio.ensure_future(speaker.play([chunk(0.2, 0.5), chunk(-0.2, 0.5)]))
        out = await drain(fake, task)

        assert await task is True
    assert fake.stream.closed

    assert not np.isnan(out).any()  # every frame asked for is written
    voiced = np.flatnonzero(np.abs(out) > 0.1)
    assert len(voiced) == pytest.approx(48_000, abs=100)  # 1 s at 48 kHz
    first, second = out[voiced[:20_000]], out[voiced[-20_000:]]
    assert np.median(first) == pytest.approx(0.2, abs=1e-3)
    assert np.median(second) == pytest.approx(-0.2, abs=1e-3)


async def test_silence_when_nothing_is_playing() -> None:
    fake = FakeOutput()
    with Speaker(device_table().devices[WASAPI_SPEAKERS], open_output=fake):
        assert np.all(fake.pull(480) == 0)


async def test_stop_cuts_playback_and_drops_the_rest() -> None:
    fake = FakeOutput()
    produced = 0

    async def synthesizer() -> AsyncIterator[AudioChunk]:
        nonlocal produced
        for _ in range(100):
            produced += 1
            yield chunk(0.3, 0.1)
            await asyncio.sleep(0)

    with Speaker(device_table().devices[WASAPI_SPEAKERS], open_output=fake) as speaker:
        task = asyncio.ensure_future(speaker.play(synthesizer()))
        for _ in range(5):
            await asyncio.sleep(0)
        assert np.abs(fake.pull(480)).max() > 0.2  # playing

        speaker.stop()  # the user pressed the key again (barge-in, P-04)
        assert np.all(fake.pull(480) == 0)  # silent from the next device block
        assert await asyncio.wait_for(task, timeout=1) is False
    assert produced < 100  # the synthesizer stream is abandoned, not drained


async def test_cancelling_play_also_silences_the_speaker() -> None:
    fake = FakeOutput()
    with Speaker(device_table().devices[WASAPI_SPEAKERS], open_output=fake) as speaker:
        task = asyncio.ensure_future(speaker.play([chunk(0.3, 2.0)]))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert np.all(fake.pull(480) == 0)


async def test_speaker_can_play_again_after_stop() -> None:
    fake = FakeOutput()
    with Speaker(device_table().devices[WASAPI_SPEAKERS], open_output=fake) as speaker:
        speaker.stop()
        task = asyncio.ensure_future(speaker.play([chunk(0.2, 0.1)]))
        out = await drain(fake, task)
        assert await task is True
        assert np.abs(out).max() > 0.1


async def test_stop_does_not_wait_for_the_next_synthesized_chunk() -> None:
    # The synthesizer may be busy for a whole sentence; barge-in must not wait for it.
    fake = FakeOutput()
    closed = asyncio.Event()

    async def slow_synthesizer() -> AsyncIterator[AudioChunk]:
        try:
            yield chunk(0.3, 0.1)
            await asyncio.Event().wait()  # next sentence never comes
            yield chunk(0.3, 0.1)
        finally:
            closed.set()

    with Speaker(device_table().devices[WASAPI_SPEAKERS], open_output=fake) as speaker:
        task = asyncio.ensure_future(speaker.play(slow_synthesizer()))
        for _ in range(5):
            await asyncio.sleep(0)
        speaker.stop()

        assert await asyncio.wait_for(task, timeout=1) is False
        assert closed.is_set()  # synthesizer stream released
        assert np.all(fake.pull(480) == 0)
