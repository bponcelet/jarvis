"""Echo cancellation on the satellite (ticket M1-13): the speaker's blocks are the reference,
the microphone's blocks are cleaned before anything listens to them. Generated arrays only."""

import asyncio

import numpy as np
import pytest

from jarvis.backends.factory import make_echo_canceller
from jarvis.backends.fake import FakeEchoCanceller
from jarvis.satellite.aec import EchoReference
from jarvis.satellite.capture import Microphone
from jarvis.satellite.playback import Speaker
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import AudioArray, AudioChunk, EchoCanceller

from .fakes import FakeInput, FakeOutput, device_table

SPEAKER, MICROPHONE = 4, 6  # WASAPI, 48 kHz: stereo speakers, mono USB microphone


async def test_the_speaker_hands_every_block_it_plays_silence_included() -> None:
    fake = FakeOutput()
    played: list[AudioArray] = []
    pulled: list[AudioArray] = []
    with Speaker(device_table().devices[SPEAKER], open_output=fake) as speaker:
        speaker.on_played = lambda block: played.append(block.copy())
        pulled.append(fake.pull(480))  # nothing to play yet: silence
        voice = AudioChunk(np.full(2400, 0.2, np.float32), 24_000)
        task = asyncio.create_task(speaker.play([voice]))
        while not task.done():
            await asyncio.sleep(0)
            pulled.append(fake.pull(480))
    assert task.result() is True
    assert len(played) == len(pulled)
    for given, out in zip(played, pulled, strict=True):
        np.testing.assert_array_equal(given, out)
    assert np.all(pulled[0] == 0) and np.any(np.concatenate(pulled) != 0)


async def test_the_reference_reaches_the_canceller_at_16_khz_on_the_loop() -> None:
    canceller = FakeEchoCanceller()
    reference = EchoReference(canceller, 48_000, asyncio.get_running_loop())
    block = np.full(4800, 0.3, np.float32)
    reference.played(block)  # from PortAudio's thread in real life
    block[:] = 0.0  # the device reuses its buffer: the reference must be a copy
    assert len(canceller.played) == 0  # not yet: it goes through the event loop
    await asyncio.sleep(0)
    assert len(canceller.played) == pytest.approx(1600, abs=100)  # 100 ms at 16 kHz
    assert np.median(canceller.played[200:]) == pytest.approx(0.3, abs=1e-3)


async def test_what_the_speaker_plays_is_removed_from_what_the_microphone_hears() -> None:
    table = device_table()
    canceller = FakeEchoCanceller(gain=1.0)  # the microphone hears exactly what is played
    reference = EchoReference(canceller, 48_000, asyncio.get_running_loop())
    fake = FakeInput()
    microphone = Microphone(table.devices[MICROPHONE], open_input=fake, echo=canceller)
    heard: list[AudioArray] = []
    microphone.start(heard.append)

    t = np.arange(960) / 48_000
    for n in range(50):  # 1 s of a 440 Hz tone, 20 ms at a time
        tone = (0.3 * np.sin(2 * np.pi * 440 * (t + n * 0.02))).astype(np.float32)
        reference.played(tone)
        fake.feed(tone)
        await asyncio.sleep(0)
    microphone.close()

    audio = np.concatenate(heard)
    assert len(audio) == pytest.approx(16_000, abs=100)
    assert np.max(np.abs(audio)) < 1e-4  # the canceller got the very same samples, in order


class Framed:
    """An echo canceller that returns only whole frames of 160 samples, as LiveKit's does."""

    def __init__(self) -> None:
        self.kept = np.zeros(0, np.float32)

    def reference(self, samples: AudioArray) -> None:
        pass

    def cancel(self, samples: AudioArray) -> AudioArray:
        self.kept = np.concatenate((self.kept, samples))
        done = len(self.kept) // 160 * 160
        out, self.kept = self.kept[:done], self.kept[done:]
        return out


async def test_a_block_the_canceller_holds_back_entirely_is_not_delivered() -> None:
    framed = Framed()
    assert isinstance(framed, EchoCanceller)
    fake = FakeInput()
    microphone = Microphone(device_table().devices[MICROPHONE], open_input=fake, echo=framed)
    heard: list[AudioArray] = []
    microphone.start(heard.append)
    fake.feed(np.zeros(240, np.float32))  # 5 ms at 48 kHz: less than a frame at 16 kHz
    await asyncio.sleep(0)
    assert heard == []
    fake.feed(np.zeros(960, np.float32))
    await asyncio.sleep(0)
    microphone.close()
    assert [len(block) % 160 for block in heard] == [0]


def test_echo_cancellation_is_off_unless_configured() -> None:
    assert make_echo_canceller(JarvisConfig(llm={"model": "test"})) is None  # type: ignore[arg-type]
    config = JarvisConfig(llm={"model": "test"}, audio={"echo_cancellation": "fake"})  # type: ignore[arg-type]
    assert isinstance(make_echo_canceller(config), FakeEchoCanceller)


def test_the_fake_keeps_only_the_reference_still_to_be_used() -> None:
    fake = FakeEchoCanceller(delay=100, gain=1.0)
    played = np.arange(1, 1001, dtype=np.float32) / 1000
    for start in range(0, 1000, 50):
        fake.reference(played[start : start + 50])
        heard = np.zeros(50, np.float32)
        heard[:] = np.concatenate([np.zeros(100, np.float32), played])[start : start + 50]
        np.testing.assert_allclose(fake.cancel(heard), 0.0, atol=1e-7)
        assert len(fake.played) <= 150  # the delay and one block, not everything
