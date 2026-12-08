"""End of speech from the voice (ticket M1-06): a tap opens listening, silence ends the utterance.

Generated arrays and an energy-based fake detector: no model, microphone or GPU.
"""

import asyncio

import numpy as np
import pytest

from jarvis.backends.fake import FakeVoiceActivityDetector
from jarvis.satellite.capture import Microphone, Recording, utterances
from jarvis.satellite.end_of_speech import ECHO_GUARD_S, EndOfSpeech
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE

from .fakes import FakeClock, FakeInput, FakeKeys, device_table

RATE = CAPTURE_SAMPLE_RATE


def voice(seconds: float) -> np.ndarray:
    """A loud tone standing for speech (the fake detector only looks at the energy)."""
    t = np.arange(round(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * RATE), np.float32)


class Live:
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


def make(
    clock: FakeClock,
    detector: FakeVoiceActivityDetector | None = None,
    live: Live | None = None,
    **overrides: float,
) -> EndOfSpeech:
    settings = {
        "end_silence_s": 0.5,
        "threshold": 0.5,
        "listen_timeout_s": 5.0,
        "min_utterance_s": 0.3,
        "max_utterance_s": 30.0,
        "pre_roll_s": 0.0,
    } | overrides
    return EndOfSpeech(detector or FakeVoiceActivityDetector(), **settings, clock=clock, live=live)


def feed(
    capture: EndOfSpeech, clock: FakeClock, audio: np.ndarray, block: int = 320
) -> list[tuple[int, Recording]]:
    """Feed `audio` block by block; returns (samples fed when it came, recording) pairs."""
    done = []
    for start in range(0, len(audio), block):
        samples = audio[start : start + block]
        clock.advance(len(samples) / RATE)
        if (recording := capture.audio(samples)) is not None:
            done.append((start + len(samples), recording))
    return done


# --- When the utterance ends ----------------------------------------------------------------


@pytest.mark.parametrize("block", [320, 333, 1024])
@pytest.mark.parametrize("end_silence_s", [0.5, 0.8])
def test_the_utterance_ends_the_configured_silence_after_the_voice(
    block: int, end_silence_s: float
) -> None:
    clock = FakeClock()
    capture = make(clock, end_silence_s=end_silence_s)
    capture.key_down()
    tapped_at = clock.now
    lead, spoken = 0.3, 1.37  # the voice stops mid-frame
    done = feed(capture, clock, np.concatenate([silence(lead), voice(spoken), silence(2.0)]), block)

    assert len(done) == 1
    fed, recording = done[0]
    ended = recording.audio.duration_s  # the recording stops at the frame that decided
    assert ended <= fed / RATE
    assert ended - (lead + spoken) == pytest.approx(end_silence_s, abs=0.05)
    # The latency budget starts when that frame was captured (the turn log stays comparable).
    assert recording.ended_monotonic == pytest.approx(tapped_at + ended)
    assert not recording.truncated


def test_a_pause_shorter_than_the_silence_does_not_cut_the_sentence() -> None:
    clock = FakeClock()
    capture = make(clock)
    capture.key_down()
    said = [voice(0.8), silence(0.4), voice(0.6), silence(0.45), voice(0.5), silence(1.0)]
    done = feed(capture, clock, np.concatenate(said))

    assert len(done) == 1
    assert done[0][1].audio.duration_s == pytest.approx(
        0.8 + 0.4 + 0.6 + 0.45 + 0.5 + 0.5, abs=0.05
    )


def test_a_longer_pause_ends_the_utterance_and_listening_closes() -> None:
    clock = FakeClock()
    capture = make(clock)
    capture.key_down()
    done = feed(capture, clock, np.concatenate([voice(0.8), silence(0.7), voice(0.6), silence(1)]))

    assert len(done) == 1  # what follows waits for the next tap (later, the wake word)
    assert done[0][1].audio.duration_s == pytest.approx(1.3, abs=0.05)


def test_nothing_is_recorded_before_the_tap() -> None:
    clock = FakeClock()
    detector = FakeVoiceActivityDetector()
    capture = make(clock, detector)

    assert feed(capture, clock, np.concatenate([voice(1.0), silence(1.0)])) == []
    assert detector.frames == 0  # the detector does not even run


def test_the_pre_roll_keeps_a_word_started_with_the_tap() -> None:
    clock = FakeClock()
    capture = make(clock, pre_roll_s=0.2)
    feed(capture, clock, np.concatenate([silence(1.0), voice(0.1)]))
    capture.key_down()
    done = feed(capture, clock, np.concatenate([voice(0.9), silence(1.0)]))

    recording = done[0][1]
    assert recording.audio.duration_s == pytest.approx(0.2 + 0.9 + 0.5, abs=0.05)
    assert np.abs(recording.audio.samples[: round(0.1 * RATE)]).max() == 0
    assert np.abs(recording.audio.samples[round(0.1 * RATE) : round(0.2 * RATE)]).max() > 0.2


def test_the_detector_starts_fresh_at_each_tap() -> None:
    clock = FakeClock()
    detector = FakeVoiceActivityDetector()
    capture = make(clock, detector)
    for _ in range(2):
        capture.key_down()
        capture.key_up()
        assert len(feed(capture, clock, np.concatenate([voice(0.6), silence(1.0)]))) == 1
    assert detector.resets == 2


# --- Minimum, maximum, nothing said ----------------------------------------------------------


def test_without_speech_listening_closes_after_the_timeout() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live, listen_timeout_s=3.0)
    capture.key_down()

    assert feed(capture, clock, silence(2.9)) == []
    assert live.events[-1] != "abandoned"
    assert feed(capture, clock, silence(0.2)) == []
    assert live.events.count("abandoned") == 1 and "ended" not in live.events
    assert feed(capture, clock, np.concatenate([voice(0.6), silence(1.0)])) == []  # closed

    capture.key_up()
    capture.key_down()  # a new tap listens again
    assert len(feed(capture, clock, np.concatenate([voice(0.6), silence(1.0)]))) == 1


def test_a_sound_shorter_than_the_minimum_is_not_an_utterance() -> None:
    clock = FakeClock()
    capture = make(clock, min_utterance_s=0.3)
    capture.key_down()
    said = [
        silence(0.2),
        voice(0.1),
        silence(0.8),
        voice(0.7),
        silence(1.0),
    ]  # a click, then speech
    done = feed(capture, clock, np.concatenate(said))

    assert len(done) == 1
    assert done[0][1].audio.duration_s == pytest.approx(0.2 + 0.1 + 0.8 + 0.7 + 0.5, abs=0.05)


def test_speech_that_never_stops_is_cut_at_the_maximum() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live, max_utterance_s=2.0, listen_timeout_s=1.0)
    capture.key_down()
    done = feed(capture, clock, voice(3.0), block=333)

    assert len(done) == 1
    recording = done[0][1]
    assert recording.truncated
    assert len(recording.audio.samples) == 2 * RATE
    assert live.events.count("ended") == 1


# --- Key and live audio ------------------------------------------------------------------------


def test_the_key_release_and_auto_repeat_change_nothing() -> None:
    clock = FakeClock()
    capture = make(clock)
    capture.key_down()
    feed(capture, clock, voice(0.5))
    capture.key_down()  # Windows repeats key-down while the key is held
    assert capture.key_up() is None
    done = feed(capture, clock, np.concatenate([voice(0.3), silence(1.0)]))

    assert len(done) == 1
    assert done[0][1].audio.duration_s == pytest.approx(0.8 + 0.5, abs=0.05)


def test_a_key_still_held_after_the_end_does_not_listen_again() -> None:
    # Held through the question, the key repeats key-down after the cut: Jarvis is
    # answering by then, and a new listening would interrupt it (review of M1-06).
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live)
    capture.key_down()
    assert len(feed(capture, clock, np.concatenate([voice(0.6), silence(1.0)]))) == 1
    capture.key_down()  # auto-repeat, the key still held
    assert feed(capture, clock, np.concatenate([voice(0.6), silence(1.0)])) == []
    assert live.events.count("started") == 1

    assert capture.key_up() is None  # released at last
    capture.key_down()  # a new press listens again
    assert len(feed(capture, clock, np.concatenate([voice(0.6), silence(1.0)]))) == 1
    assert live.events.count("started") == 2


# --- Follow-up window (M1-09) -------------------------------------------------------------------


def test_the_follow_up_window_listens_without_the_key() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live, pre_roll_s=0.2)
    feed(capture, clock, voice(0.3))  # the end of Jarvis's own voice: no pre-roll is kept

    capture.open(timeout_s=8.0)
    done = feed(capture, clock, np.concatenate([silence(2.0), voice(0.7), silence(1.0)]))

    assert len(done) == 1
    # The first ECHO_GUARD_S are dropped: the tail of Jarvis's voice in the room.
    expected = 2.0 - ECHO_GUARD_S + 0.7 + 0.5
    assert done[0][1].audio.duration_s == pytest.approx(expected, abs=0.05)
    assert live.events[0] == "started" and live.events[-1] == "ended"


def test_the_end_of_jarvis_s_voice_does_not_open_a_question() -> None:
    clock = FakeClock()
    capture = make(clock)
    capture.open(timeout_s=8.0)
    echo = voice(ECHO_GUARD_S - 0.05)  # still heard as the window opens
    done = feed(capture, clock, np.concatenate([echo, silence(1.0), voice(0.7), silence(1.0)]))

    assert len(done) == 1  # only the person's question
    # The echo and the rest of the guard dropped: 0.95 s of the silence remain.
    assert done[0][1].audio.duration_s == pytest.approx(0.95 + 0.7 + 0.5, abs=0.05)


def test_a_key_pressed_in_the_window_and_held_does_not_listen_again() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live)
    capture.open(timeout_s=8.0)
    capture.key_down()  # pressed during the window, then held
    assert len(feed(capture, clock, np.concatenate([voice(0.7), silence(1.0)]))) == 1
    capture.key_down()  # auto-repeat after the end
    assert feed(capture, clock, np.concatenate([voice(0.7), silence(1.0)])) == []
    assert live.events.count("started") == 1


def test_the_follow_up_window_closes_after_its_own_timeout() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live, listen_timeout_s=5.0)
    capture.open(timeout_s=8.0)

    assert feed(capture, clock, silence(7.9)) == []  # longer than a tap's 5 s
    assert "abandoned" not in live.events
    assert feed(capture, clock, silence(0.2)) == []
    assert live.events[-1] == "abandoned"
    assert feed(capture, clock, np.concatenate([voice(0.7), silence(1.0)])) == []  # ignored

    capture.key_down()  # a tap still works, with the tap's timeout
    capture.key_up()
    assert feed(capture, clock, silence(5.1)) == []
    assert live.events.count("abandoned") == 2


def test_opening_while_listening_changes_nothing() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live)
    capture.key_down()
    feed(capture, clock, voice(0.4))
    capture.open(timeout_s=8.0)

    assert len(feed(capture, clock, np.concatenate([voice(0.3), silence(1.0)]))) == 1
    assert live.events.count("started") == 1


def test_a_window_longer_than_the_maximum_is_refused() -> None:
    capture = make(FakeClock(), max_utterance_s=10.0)
    with pytest.raises(ValueError):
        capture.open(timeout_s=10.0)


def test_live_audio_follows_the_utterance() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, live=live, pre_roll_s=0.1)
    feed(capture, clock, silence(0.5))
    capture.key_down()
    assert live.events == ["started", "recorded", "recorded", "recorded", "recorded", "recorded"]
    done = feed(capture, clock, np.concatenate([voice(0.7), silence(1.0)]))

    assert live.events[-1] == "ended" and "abandoned" not in live.events
    np.testing.assert_array_equal(np.concatenate(live.samples), done[0][1].audio.samples)


def test_invalid_settings_are_rejected() -> None:
    clock = FakeClock()
    with pytest.raises(ValueError):
        make(clock, end_silence_s=0)
    with pytest.raises(ValueError):
        make(clock, min_utterance_s=2.0, max_utterance_s=1.0)
    with pytest.raises(ValueError):
        make(clock, threshold=1.5)
    with pytest.raises(ValueError):  # silence would be cut at the maximum as an utterance
        make(clock, listen_timeout_s=30.0, max_utterance_s=30.0)


async def test_utterances_yields_a_recording_without_a_key_release() -> None:
    fake_input, keys = FakeInput(), FakeKeys()
    microphone = Microphone(device_table().devices[6], open_input=fake_input)  # mono, 48 kHz
    capture = make(FakeClock())
    stream = utterances(microphone, keys, capture)
    next_recording = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0)

    keys.press()  # a tap: pressed and released at once
    keys.release()
    await asyncio.sleep(0)
    native = np.repeat(np.concatenate([voice(0.6), silence(1.0)]), 3)  # 16 kHz to 48 kHz
    for start in range(0, len(native), 960):
        fake_input.feed(native[start : start + 960])
    recording = await asyncio.wait_for(next_recording, timeout=1)
    await stream.aclose()

    assert recording.audio.duration_s == pytest.approx(1.1, abs=0.06)
    assert keys.stopped and fake_input.stream.closed
