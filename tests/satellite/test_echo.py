"""`jarvis echo` (ticket P-01): hold the key, speak, release, hear yourself. Memory only."""

import asyncio
import io

import numpy as np
import pytest

from jarvis.satellite.echo import run_echo
from jarvis.shared.config import AudioSettings

from .fakes import FakeInput, FakeKeys, FakeOutput, device_table


async def test_echo_plays_back_what_was_recorded_while_the_key_was_held() -> None:
    fake_input, fake_output, keys, out = FakeInput(), FakeOutput(), FakeKeys(), io.StringIO()
    settings = AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0)
    task = asyncio.ensure_future(
        run_echo(
            settings,
            device_table(),
            keys=keys,
            open_input=fake_input,
            open_output=fake_output,
            out=out,
        )
    )
    await asyncio.sleep(0)
    assert fake_input.device is not None and fake_input.device.index == 5  # WASAPI defaults
    assert fake_output.device is not None and fake_output.device.index == 4
    assert "ctrl_r" in out.getvalue()  # tells the operator which key to hold

    t = np.arange(48_000) / 48_000
    voice = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    keys.press()
    await asyncio.sleep(0)
    for start in range(0, len(voice), 960):
        fake_input.feed(np.repeat(voice[start : start + 960, None], 4, axis=1))
    await asyncio.sleep(0)
    keys.release()

    played = []
    for _ in range(200):
        await asyncio.sleep(0)
        played.append(fake_output.pull(480))
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    audio = np.concatenate(played)
    assert np.count_nonzero(np.abs(audio) > 0.1) > 40_000  # about 1 s of tone at 48 kHz
    spectrum = np.abs(np.fft.rfft(audio))
    assert np.fft.rfftfreq(len(audio), 1 / 48_000)[np.argmax(spectrum)] == pytest.approx(440, abs=1)
    assert "1.0 s" in out.getvalue()
    assert keys.stopped and fake_input.stream.closed and fake_output.stream.closed
