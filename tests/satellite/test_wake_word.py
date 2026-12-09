"""The wake word opens listening as a tap does (ticket M1-07).

Generated arrays and energy-based fakes: a loud frame is the name, any sound is speech.
No model, microphone or GPU.
"""

import numpy as np

from jarvis.backends.fake import FakeVoiceActivityDetector, FakeWakeWordDetector
from jarvis.satellite.capture import Recording
from jarvis.satellite.end_of_speech import EndOfSpeech
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE

from .fakes import FakeClock

RATE = CAPTURE_SAMPLE_RATE


def tone(seconds: float, amplitude: float) -> np.ndarray:
    t = np.arange(round(seconds * RATE)) / RATE
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def name(seconds: float = 0.4) -> np.ndarray:
    """Loud enough for the fake wake-word detector (frame RMS above 0.5)."""
    return tone(seconds, 0.9)


def voice(seconds: float) -> np.ndarray:
    """Speech for the fake voice detector, not the name."""
    return tone(seconds, 0.3)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * RATE), np.float32)


class Live:
    def __init__(self) -> None:
        self.events: list[str] = []

    def started(self) -> None:
        self.events.append("started")

    def recorded(self, samples: np.ndarray) -> None:
        pass

    def ended(self) -> None:
        self.events.append("ended")

    def abandoned(self) -> None:
        self.events.append("abandoned")


def make(
    clock: FakeClock,
    wake: FakeWakeWordDetector,
    *,
    live: Live | None = None,
    heard: list[float] | None = None,
    barge_in_s: float = 0.0,
) -> EndOfSpeech:
    return EndOfSpeech(
        FakeVoiceActivityDetector(),
        end_silence_s=0.5,
        threshold=0.5,
        listen_timeout_s=5.0,
        min_utterance_s=0.3,
        max_utterance_s=30.0,
        pre_roll_s=0.2,
        clock=clock,
        live=live,
        barge_in_s=barge_in_s,
        wake_word=wake,
        wake_threshold=0.9,
        wake_pre_roll_s=1.0,
        on_wake=heard.append if heard is not None else None,
    )


def feed(capture: EndOfSpeech, clock: FakeClock, audio: np.ndarray) -> list[Recording]:
    done = []
    for start in range(0, len(audio), 320):
        samples = audio[start : start + 320]
        clock.advance(len(samples) / RATE)
        if (recording := capture.audio(samples)) is not None:
            done.append(recording)
    return done


def test_the_name_opens_listening_and_the_question_keeps_it() -> None:
    clock, heard = FakeClock(), []
    capture = make(clock, FakeWakeWordDetector(), heard=heard)

    done = feed(capture, clock, np.concatenate([silence(1.0), name(), voice(1.0), silence(1.0)]))

    assert heard == [1.0]
    assert len(done) == 1
    audio = done[0].audio.samples
    assert np.max(np.abs(audio)) > 0.8  # the name, from the wake pre-roll
    # The second frame of the name fired (the first holds silence): 1 s before it, then
    # the rest of the name (0.28 s), the question (1 s) and the end of speech (0.51 s).
    assert 2.7 < done[0].audio.duration_s < 2.9


def test_the_name_alone_is_not_a_question() -> None:
    clock, live = FakeClock(), Live()
    capture = make(clock, FakeWakeWordDetector(), live=live)

    done = feed(capture, clock, np.concatenate([silence(1.0), name(0.25), silence(6.0)]))

    assert done == []  # the name is not counted as speech: the listening times out
    assert live.events == ["started", "abandoned"]


def test_jarvis_cannot_wake_itself() -> None:
    clock, heard = FakeClock(), []
    wake = FakeWakeWordDetector()
    capture = make(clock, wake, heard=heard)

    capture.speaking(True)
    assert feed(capture, clock, name(1.0)) == []
    capture.speaking(False)
    assert feed(capture, clock, name(0.2)) == []  # the end of its voice, still in the room

    assert heard == []
    assert wake.frames == 0


def test_the_name_is_heard_again_once_jarvis_is_silent() -> None:
    clock, heard = FakeClock(), []
    wake = FakeWakeWordDetector()
    capture = make(clock, wake, heard=heard)
    capture.speaking(True)
    capture.speaking(False)
    resets = wake.resets

    feed(capture, clock, np.concatenate([silence(1.0), name()]))

    assert heard == [1.0]
    assert wake.resets == resets + 1  # what it heard before Jarvis spoke is forgotten


def test_after_a_question_the_detector_starts_afresh() -> None:
    clock, heard = FakeClock(), []
    wake = FakeWakeWordDetector()
    capture = make(clock, wake, heard=heard)
    # The question ends 0.5 s into the last second of silence; the rest is heard afresh.
    first = np.concatenate([silence(1.0), name(), voice(1.0), silence(1.0)])

    assert len(feed(capture, clock, first)) == 1
    assert wake.resets == 2  # at the start, then after the question


def test_a_tap_still_opens_listening() -> None:
    clock = FakeClock()
    wake = FakeWakeWordDetector()
    capture = make(clock, wake)
    feed(capture, clock, silence(0.5))

    capture.key_down()
    capture.key_up()
    done = feed(capture, clock, np.concatenate([voice(1.0), silence(1.0)]))

    assert len(done) == 1
    assert done[0].audio.duration_s < 2.0  # the key's pre-roll (0.2 s), not the name's


def test_without_a_wake_word_nothing_is_scored() -> None:
    clock = FakeClock()
    capture = EndOfSpeech(
        FakeVoiceActivityDetector(),
        end_silence_s=0.5,
        threshold=0.5,
        listen_timeout_s=5.0,
        min_utterance_s=0.3,
        max_utterance_s=30.0,
        pre_roll_s=0.2,
        clock=clock,
    )

    assert feed(capture, clock, np.concatenate([silence(1.0), name(), silence(1.0)])) == []
    assert capture.buffered_s <= 0.2 + 1e-9
