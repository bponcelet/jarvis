"""The wake word opens listening as a tap does (ticket M1-07).

Generated arrays and energy-based fakes: a loud frame is the name, any sound is speech.
No model, microphone or GPU.
"""

import numpy as np
import pytest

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
    called: list[str] | None = None,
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
        wake_reply_s=1.0,
        on_name_alone=(lambda: called.append("name")) if called is not None else None,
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


def test_the_question_keeps_none_of_jarvis_s_voice() -> None:
    clock = FakeClock()
    capture = make(clock, FakeWakeWordDetector())
    capture.speaking(True)
    feed(capture, clock, voice(2.0))  # Jarvis, through the speakers
    capture.speaking(False)  # no follow-up window: a timer ring, or follow_up_s 0

    done = feed(capture, clock, np.concatenate([name(0.6), voice(1.0), silence(1.0)]))

    assert len(done) == 1
    audio = done[0].audio.samples
    # Only what the detector heard, after the echo guard: the rest of the name and the
    # question, never Jarvis's voice before them.
    assert np.max(np.abs(audio[: round(0.05 * RATE)])) > 0.8  # starts in the name


def test_with_barge_in_on_the_name_still_wakes_after_jarvis_spoke() -> None:
    clock, heard = FakeClock(), []
    capture = make(clock, FakeWakeWordDetector(), heard=heard, barge_in_s=0.3)
    capture.speaking(True)
    feed(capture, clock, silence(1.0))
    capture.speaking(False)

    done = feed(capture, clock, np.concatenate([silence(1.0), name(), voice(1.0), silence(1.0)]))

    assert heard == [1.0] and len(done) == 1
    assert done[0].audio.duration_s < 2.9  # 1 s of the name's pre-roll at most


def test_no_wake_word_in_the_follow_up_window_but_after_it() -> None:
    clock, heard = FakeClock(), []
    capture = make(clock, FakeWakeWordDetector(), heard=heard)
    capture.speaking(True)
    capture.speaking(False)
    assert capture.open(1.0)

    feed(capture, clock, silence(1.0))  # the window closes on its last block
    assert heard == []
    feed(capture, clock, name(0.25))  # at once: a guard left over would swallow it all

    assert heard == [1.0]  # no echo guard left over: it was spent in the window


def test_blocks_of_any_size_find_the_name_on_the_same_frame() -> None:
    audio = np.concatenate([silence(1.0), name(), voice(1.0), silence(1.0)])
    lengths = []
    for block in (320, 441, 1000):
        clock = FakeClock()
        capture = make(clock, FakeWakeWordDetector())
        done = []
        for start in range(0, len(audio), block):
            if (recording := capture.audio(audio[start : start + block])) is not None:
                done.append(recording)
        assert len(done) == 1
        lengths.append(len(done[0].audio.samples))
    # The pre-roll ends at the block that completed the frame: within one block.
    assert max(lengths) - min(lengths) <= 1000


class Hesitant(FakeWakeWordDetector):
    """Scores the name 0.7: above its own threshold (0.5), below a stricter one."""

    def score(self, frame: np.ndarray) -> float:
        return 0.7 * super().score(frame)


@pytest.mark.parametrize(("threshold", "wakes"), [(None, True), (0.8, False), (0.6, True)])
def test_the_configured_threshold_overrides_the_model_s(
    threshold: float | None, wakes: bool
) -> None:
    from jarvis.satellite.end_of_speech import make_capture
    from jarvis.shared.config import AudioSettings, WakeWordSettings

    clock, heard = FakeClock(), []
    capture = make_capture(
        AudioSettings(mode="voice", pre_roll_s=0.2),
        FakeVoiceActivityDetector(),
        clock=clock,
        wake_word=Hesitant(),
        wake=WakeWordSettings(enabled=True, threshold=threshold),
        on_wake=heard.append,
    )
    assert isinstance(capture, EndOfSpeech)

    feed(capture, clock, np.concatenate([silence(1.0), name(), voice(1.0), silence(1.0)]))

    assert bool(heard) is wakes


def test_the_name_alone_is_answered_after_a_second_of_silence() -> None:
    clock, live, called = FakeClock(), Live(), []
    capture = make(clock, FakeWakeWordDetector(), live=live, called=called)

    assert feed(capture, clock, np.concatenate([silence(1.0), name(0.25), silence(0.5)])) == []
    assert called == []  # a pause after the name: the question may still come
    assert feed(capture, clock, silence(1.0)) == []

    assert called == ["name"]  # once, when listening closed
    assert live.events == ["started", "abandoned"]
    assert feed(capture, clock, silence(6.0)) == [] and called == ["name"]


def test_speech_after_a_pause_is_a_question_not_a_call() -> None:
    clock, called = FakeClock(), []
    capture = make(clock, FakeWakeWordDetector(), called=called)

    audio = np.concatenate([silence(1.0), name(0.25), silence(0.5), voice(1.0), silence(1.0)])
    done = feed(capture, clock, audio)

    assert len(done) == 1 and called == []


def test_a_tap_with_nothing_said_is_not_a_call() -> None:
    clock, called = FakeClock(), []
    capture = make(clock, FakeWakeWordDetector(), called=called)

    capture.key_down()
    capture.key_up()
    assert feed(capture, clock, silence(6.0)) == []

    assert called == []


def test_the_window_after_oui_closes_in_silence_without_another_oui() -> None:
    clock, called = FakeClock(), []
    capture = make(clock, FakeWakeWordDetector(), called=called)
    feed(capture, clock, np.concatenate([silence(1.0), name(0.25), silence(1.5)]))
    assert called == ["name"]

    assert capture.open(1.0)  # after "Oui ?"
    assert feed(capture, clock, silence(2.0)) == []

    assert called == ["name"]  # not "Oui ?" again, and again


def test_a_question_after_the_name_then_a_silent_tap_is_not_a_call() -> None:
    clock, called = FakeClock(), []
    capture = make(clock, FakeWakeWordDetector(), called=called)
    audio = np.concatenate([silence(1.0), name(0.25), voice(1.0), silence(1.0)])
    assert len(feed(capture, clock, audio)) == 1

    capture.key_down()
    capture.key_up()
    assert feed(capture, clock, silence(6.0)) == []

    assert called == []
