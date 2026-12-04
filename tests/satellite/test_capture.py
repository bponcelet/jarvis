"""Push-to-talk capture (ticket P-01): hold the key to record, release to end the utterance."""

import asyncio
from datetime import UTC, datetime

import numpy as np
import pytest

from jarvis.satellite.capture import Microphone, PushToTalk, utterances
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE

from .fakes import FakeClock, FakeInput, FakeKeys, device_table

BLOCK = 320  # 20 ms at 16 kHz


def block(value: float, frames: int = BLOCK) -> np.ndarray:
    return np.full(frames, value, dtype=np.float32)


def make_ptt(clock: FakeClock, **overrides: float) -> PushToTalk:
    settings = {"min_utterance_s": 0.3, "max_utterance_s": 30.0, "pre_roll_s": 0.0} | overrides
    return PushToTalk(**settings, clock=clock)


def speak(ptt: PushToTalk, clock: FakeClock, seconds: float, value: float = 0.1) -> None:
    for _ in range(round(seconds / 0.02)):
        clock.advance(0.02)
        assert ptt.audio(block(value)) is None


# --- State machine -------------------------------------------------------------------------


def test_holding_the_key_records_and_releasing_it_ends_the_utterance() -> None:
    clock = FakeClock()
    ptt = make_ptt(clock)

    ptt.audio(block(0.9))  # before the press: not recorded
    ptt.key_down()
    pressed_at = clock.now
    speak(ptt, clock, 1.0)
    recording = ptt.key_up()
    ptt.audio(block(0.9))  # after the release: not recorded

    assert recording is not None
    assert recording.audio.sample_rate == CAPTURE_SAMPLE_RATE
    assert recording.audio.samples.dtype == np.float32
    assert recording.audio.duration_s == pytest.approx(1.0)
    assert np.all(recording.audio.samples == np.float32(0.1))
    assert recording.ended_monotonic == clock.now  # end of speech, for latency (P-08)
    assert recording.ended_monotonic - pressed_at == pytest.approx(1.0)
    assert recording.started_at.tzinfo is UTC and recording.ended_at >= recording.started_at
    assert not recording.truncated


def test_key_auto_repeat_does_not_restart_the_recording() -> None:
    # Windows repeats key-down events while a key is held.
    clock = FakeClock()
    ptt = make_ptt(clock)

    ptt.key_down()
    speak(ptt, clock, 0.5)
    ptt.key_down()
    speak(ptt, clock, 0.5)
    ptt.key_down()
    recording = ptt.key_up()

    assert recording is not None and recording.audio.duration_s == pytest.approx(1.0)
    assert ptt.key_up() is None  # a second release is ignored


def test_a_tap_shorter_than_the_minimum_is_ignored() -> None:
    clock = FakeClock()
    ptt = make_ptt(clock, min_utterance_s=0.3)

    ptt.key_down()
    speak(ptt, clock, 0.2)
    assert ptt.key_up() is None

    ptt.key_down()  # the next press works normally
    speak(ptt, clock, 0.4)
    assert ptt.key_up() is not None


def test_recording_is_cut_at_the_maximum_duration() -> None:
    clock = FakeClock()
    ptt = make_ptt(clock, max_utterance_s=1.0)

    ptt.key_down()
    results = []
    for _ in range(70):  # 1.4 s while the key stays held
        clock.advance(0.02)
        results.append(ptt.audio(block(0.1, frames=BLOCK + 13)))  # not a divisor of 16000
    recordings = [r for r in results if r is not None]

    assert len(recordings) == 1
    assert recordings[0].truncated
    assert len(recordings[0].audio.samples) == CAPTURE_SAMPLE_RATE  # exactly 1.0 s
    assert ptt.key_up() is None  # the release after the cut adds nothing


def test_pre_roll_keeps_the_start_of_the_first_word() -> None:
    # People often start speaking as they press the key.
    clock = FakeClock()
    ptt = make_ptt(clock, pre_roll_s=0.1)

    for value in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):  # 120 ms before the press: last 100 ms kept
        ptt.audio(block(value))
    ptt.key_down()
    speak(ptt, clock, 0.4)
    recording = ptt.key_up()

    assert recording is not None
    samples = recording.audio.samples
    assert len(samples) == 1600 + 6400  # 0.1 s pre-roll + 0.4 s held
    assert samples[0] == np.float32(0.6) and samples[1599] == np.float32(0.95)
    assert np.all(samples[1600:] == np.float32(0.1))


def test_released_audio_does_not_leak_into_the_next_recording() -> None:
    clock = FakeClock()
    ptt = make_ptt(clock, pre_roll_s=0.1)

    ptt.key_down()
    speak(ptt, clock, 0.5, value=0.3)
    ptt.key_up()
    ptt.key_down()
    speak(ptt, clock, 0.5, value=0.4)
    second = ptt.key_up()

    assert second is not None and np.all(second.audio.samples == np.float32(0.4))


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_utterance_s"):
        make_ptt(FakeClock(), min_utterance_s=2.0, max_utterance_s=1.0)


# --- Microphone and key wiring ---------------------------------------------------------------


async def test_microphone_downmixes_and_resamples_to_16_khz() -> None:
    fake = FakeInput()
    table = device_table()
    mic = Microphone(table.devices[5], open_input=fake)  # 4 channels at 48 kHz
    received: list[np.ndarray] = []

    mic.start(received.append)
    assert fake.stream.started
    channels = np.zeros((4800, 4), np.float32)
    channels[:, 0] = 0.4  # one capsule hears the voice, the others silence
    for _ in range(10):
        fake.feed(channels)  # from the PortAudio thread in real life
    await asyncio.sleep(0)  # blocks are handed to the event loop
    mic.close()

    audio = np.concatenate(received)
    assert audio.dtype == np.float32
    assert len(audio) == pytest.approx(16_000, abs=100)  # 1 s at 16 kHz, minus filter delay
    assert np.median(audio[1000:]) == pytest.approx(0.1, abs=1e-3)  # mean of 4 channels
    assert fake.stream.closed


async def test_utterances_yields_one_recording_per_key_hold() -> None:
    fake_input, keys = FakeInput(), FakeKeys()
    mic = Microphone(device_table().devices[6], open_input=fake_input)  # mono, 48 kHz
    ptt = PushToTalk(min_utterance_s=0.0, max_utterance_s=30.0, pre_roll_s=0.0)

    stream = utterances(mic, keys, ptt)
    next_recording = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0)

    keys.press()  # from the keyboard hook thread in real life
    await asyncio.sleep(0)
    for _ in range(25):  # 0.5 s of audio while the key is held
        fake_input.feed(np.full(960, 0.2, np.float32))
    await asyncio.sleep(0)
    keys.release()
    recording = await asyncio.wait_for(next_recording, timeout=1)
    await stream.aclose()

    assert recording.audio.sample_rate == 16_000
    assert recording.audio.duration_s == pytest.approx(0.5, abs=0.01)
    assert isinstance(recording.started_at, datetime)
    assert keys.stopped and fake_input.stream.closed  # nothing keeps listening afterwards


# --- Live audio for incremental transcription (ticket P-02b) ---------------------------------


class Live:
    """Records the live events PushToTalk sends while the key is held."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.samples: list[np.ndarray] = []

    def started(self) -> None:
        self.events.append("started")

    def recorded(self, samples: np.ndarray) -> None:
        self.events.append("recorded")
        self.samples.append(samples)

    def ended(self) -> None:
        self.events.append("ended")

    def abandoned(self) -> None:
        self.events.append("abandoned")


def test_live_audio_follows_the_recording_including_pre_roll() -> None:
    clock, live = FakeClock(), Live()
    ptt = PushToTalk(
        min_utterance_s=0.3, max_utterance_s=30.0, pre_roll_s=0.1, clock=clock, live=live
    )

    for value in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        ptt.audio(block(value))
    assert live.events == []  # nothing is sent before the press
    ptt.key_down()
    ptt.key_down()  # auto-repeat
    speak(ptt, clock, 0.4)
    recording = ptt.key_up()

    assert recording is not None
    assert live.events[0] == "started" and live.events.count("started") == 1
    assert live.events[-1] == "ended" and "abandoned" not in live.events
    np.testing.assert_array_equal(np.concatenate(live.samples), recording.audio.samples)


def test_live_audio_stops_at_the_maximum_duration() -> None:
    clock, live = FakeClock(), Live()
    ptt = PushToTalk(
        min_utterance_s=0.0, max_utterance_s=1.0, pre_roll_s=0.0, clock=clock, live=live
    )
    ptt.key_down()
    for _ in range(70):
        clock.advance(0.02)
        ptt.audio(block(0.1, frames=BLOCK + 13))

    assert sum(len(s) for s in live.samples) == CAPTURE_SAMPLE_RATE  # exactly 1.0 s
    assert live.events.count("ended") == 1


def test_a_tap_too_short_is_abandoned() -> None:
    clock, live = FakeClock(), Live()
    ptt = PushToTalk(
        min_utterance_s=0.3, max_utterance_s=30.0, pre_roll_s=0.0, clock=clock, live=live
    )
    ptt.key_down()
    speak(ptt, clock, 0.1)

    assert ptt.key_up() is None
    assert live.events[0] == "started" and live.events[-1] == "abandoned"
    assert "ended" not in live.events
    ptt.key_up()  # a stray release abandons nothing more
    assert live.events.count("abandoned") == 1
