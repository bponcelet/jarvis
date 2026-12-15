"""End of speech from the voice (ticket M1-06, technical spec section 5, step 3).

With `audio.mode: voice`, a tap on the key opens listening; the utterance ends once the
voice has stopped for `end_silence_s` (500 ms by default), so nobody has to hold the key.
Nothing is listened to before the tap or the wake word (below), except the pre-roll.

A `VoiceActivityDetector` (Silero) scores the audio in frames of 32 ms. Speech starts at a
frame above `threshold` and goes on until `end_silence_s` of frames below
`threshold - 0.15` (Silero's own hysteresis). The silence is counted in whole frames,
rounded up (16 frames, 512 ms, for 500 ms): a pause shorter than `end_silence_s` never
cuts a sentence, and the end comes between `end_silence_s` and one frame more after the
voice stops. Silero hears the end of a syllable until it fades to about -50 dB.

The end of the utterance is the frame that decided it: the recording stops there, and its
`ended_monotonic`, where the latency budget starts, is when that frame was captured. The
turn log keeps measuring from the end of speech, as with the key.

After an answer, `open` listens again without the key for `audio.follow_up_s`, so the
person can go on without tapping (follow-up window, M1-09). It keeps no pre-roll, and it
drops its first `ECHO_GUARD_S`: what comes then is still Jarvis's own voice, from the
sound card's buffer, the room, and microphone blocks already on their way.

While Jarvis speaks (`speaking(True)`), speech over it starts a question, as a tap would
(barge-in, M1-08). Silero hears Jarvis's own voice too when it comes out of speakers, so
a frame only counts as the person's when Silero hears speech and the frame is
`barge_in_margin` times louder than Jarvis's voice at the microphone. That level is the
70th percentile of the last `ECHO_HISTORY_S` of frames kept: every frame during the first
`ECHO_LEARN_S` after Jarvis's first sound (no barge-in then), afterwards only the frames
where Silero hears speech that is not the person's, so that pauses in an answer do not
lower it. A ring's chime is played apart from its words: its level is dropped when they start.
`barge_in_s` of such frames (10 of the last 13 for 300 ms) interrupt Jarvis; the question
keeps them from the first one, with the pre-roll before them. With a
headset, Jarvis's voice barely reaches the microphone and any voice interrupts it.

With a `WakeWordDetector` (M1-07), the name opens listening as a tap does. It is scored
on every 80 ms frame while nothing is recorded and Jarvis is silent: never over Jarvis's
own voice, nor during the `ECHO_GUARD_S` after it, and the detector starts afresh after
each of these gaps. The guard assumes Jarvis's sound reaches the microphone within 300 ms
of its last chunk being played: true of the laptop's speakers, not of a Bluetooth speaker
(as for barge-in). The question keeps `wake_pre_roll_s` from before the frame that heard
the name (within one microphone block), never further back than the detector heard, so
the name itself and what
follows it in the same breath are transcribed (the fast intents already ignore the name).
That audio is not scored for speech: the name alone is not a question. When no speech
follows within `wake_reply_s`, listening closes and `on_name_alone` is called: Jarvis
answers "Oui ?" and listens again.

Audio only lives in memory (AGENTS rule 4), as in `PushToTalk`.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

import numpy as np

from jarvis.satellite.capture import Capture, LiveAudio, PreRoll, PushToTalk, Recording
from jarvis.shared.config import AudioSettings, WakeWordSettings
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioArray,
    AudioChunk,
    VoiceActivityDetector,
    WakeWordDetector,
)

log = logging.getLogger(__name__)

HYSTERESIS = 0.15  # speech goes on until the probability drops this far below the threshold
ECHO_GUARD_S = 0.3  # dropped when the follow-up window opens: the end of Jarvis's voice
ECHO_LEARN_S = 0.5  # of each playback, to learn how loud Jarvis is at the microphone
ECHO_HISTORY_S = 2.0  # how far back that level is taken
ECHO_PERCENTILE = 70
BARGE_IN_SLACK = 3  # frames of the barge-in window that may fall short (syllable gaps)


class EndOfSpeech:
    """A `Capture` whose utterances end when the voice stops. Runs on the event loop."""

    def __init__(
        self,
        detector: VoiceActivityDetector,
        *,
        end_silence_s: float,
        threshold: float,
        listen_timeout_s: float,
        min_utterance_s: float,
        max_utterance_s: float,
        pre_roll_s: float,
        clock: Callable[[], float] = time.monotonic,
        live: LiveAudio | None = None,
        barge_in_s: float = 0.0,
        barge_in_margin: float = 2.0,
        wake_word: WakeWordDetector | None = None,
        wake_threshold: float = 0.5,
        wake_pre_roll_s: float = 1.2,
        on_wake: Callable[[float], None] | None = None,
        wake_reply_s: float = 1.0,
        on_name_alone: Callable[[], None] | None = None,
    ) -> None:
        if end_silence_s <= 0 or listen_timeout_s <= 0:
            raise ValueError("expected end_silence_s > 0 and listen_timeout_s > 0")
        if not 0 < threshold < 1:
            raise ValueError("expected 0 < threshold < 1")
        if not 0 <= min_utterance_s < max_utterance_s:
            raise ValueError("expected 0 <= min_utterance_s < max_utterance_s")
        if listen_timeout_s >= max_utterance_s:
            raise ValueError("expected listen_timeout_s < max_utterance_s")
        if wake_reply_s <= 0:
            raise ValueError("expected wake_reply_s > 0")
        self._detector = detector
        frame = detector.frame_samples
        self._frame = frame
        self._silence_frames = math.ceil(end_silence_s * CAPTURE_SAMPLE_RATE / frame)
        self._min_speech_frames = math.ceil(min_utterance_s * CAPTURE_SAMPLE_RATE / frame)
        self._tap_timeout_samples = round(listen_timeout_s * CAPTURE_SAMPLE_RATE)
        self._timeout_samples = self._tap_timeout_samples
        self._max_samples = round(max_utterance_s * CAPTURE_SAMPLE_RATE)
        self._threshold = threshold
        self._low = max(threshold - HYSTERESIS, 0.01)
        self._pre_roll_s = pre_roll_s
        # Wake word (M1-07): the idle pre-roll also holds the name before the frame that heard it.
        self._wake = wake_word
        self._wake_threshold = wake_threshold
        self._wake_pre_roll_s = wake_pre_roll_s
        self._idle_pre_roll_s = max(pre_roll_s, wake_pre_roll_s) if wake_word else pre_roll_s
        self._on_wake = on_wake
        self._wake_reply_samples = round(wake_reply_s * CAPTURE_SAMPLE_RATE)
        self._on_name_alone = on_name_alone
        self._woken = False  # this listening was opened by the name
        self._wake_pending = np.zeros(0, np.float32)
        self._wake_fresh = True  # reset the detector before its next frame
        self._wake_skip = 0  # samples still to drop: the end of Jarvis's voice
        self._wake_heard = 0  # samples the detector heard since its reset: the pre-roll's limit
        self._jarvis_speaking = False
        self._pre_roll = PreRoll(self._idle_pre_roll_s)
        # Barge-in (M1-08): 0 frames when off.
        self._barge_frames = math.ceil(barge_in_s * CAPTURE_SAMPLE_RATE / frame)
        self._barge_margin = barge_in_margin
        self._watching = False
        self._watch_pending = np.zeros(0, np.float32)
        self._over: deque[bool] = deque(maxlen=self._barge_frames + BARGE_IN_SLACK)
        self._watched = 0  # frames scored since Jarvis's first sound
        self._barged_s = 0.0  # how long the speech that interrupted had lasted
        self._echo: deque[float] = deque(maxlen=round(ECHO_HISTORY_S * CAPTURE_SAMPLE_RATE / frame))
        self._learn_frames = round(ECHO_LEARN_S * CAPTURE_SAMPLE_RATE / frame)
        self._clock = clock
        self._live = live
        self._state: Literal["idle", "listening"] = "idle"
        self._held = False  # the key is down: its auto-repeat must not open listening again
        self._blocks: list[AudioArray] = []
        self._pending = np.zeros(0, np.float32)  # audio not scored yet (less than a frame)
        self._listened = 0  # samples since the tap
        self._skip = 0  # samples still to drop before scoring (follow-up window)
        self._speaking = False
        self._speech_frames = 0  # from the first speech frame to the last one
        self._silent_frames = 0  # since the last speech frame
        self._started_at = datetime.now(UTC)
        self._started_monotonic = 0.0

    def key_down(self) -> None:
        was_held, self._held = self._held, True
        if was_held or self._state != "idle":
            return  # auto-repeat (even after the end), or a tap while listening
        self._listen(self._pre_roll.take(self._pre_roll_s), self._tap_timeout_samples)

    @property
    def buffered_s(self) -> float:
        """Audio held right now, recording, frames not scored yet and pre-roll.

        Idle and Jarvis silent: the pre-roll, and the wake word's frame not scored yet.
        """
        blocks = sum(len(block) for block in self._blocks)
        unscored = len(self._pending) + len(self._watch_pending) + len(self._wake_pending)
        return (blocks + unscored) / CAPTURE_SAMPLE_RATE + self._pre_roll.seconds

    def speaking(self, on: bool) -> None:
        """Jarvis starts or stops playing: watch for a person speaking over it (M1-08).

        The wake word is not heard while Jarvis speaks, nor for `ECHO_GUARD_S` after.
        """
        if on != self._jarvis_speaking:
            self._jarvis_speaking = on
            self._wake_fresh = True
            # A barge-in or a tap stops Jarvis while listening: its scoring skips the guard.
            idle = not on and self._state == "idle"
            self._wake_skip = round(ECHO_GUARD_S * CAPTURE_SAMPLE_RATE) if idle else 0
        if not self._barge_frames or on == self._watching:
            return
        self._watching = on
        if on:
            self._watch_pending = np.zeros(0, np.float32)
            self._over.clear()
            self._echo.clear()
            self._watched = 0
            if self._state == "idle":
                self._detector.reset()
            # Room for the speech that interrupts (its window may hold gaps), the frame not
            # scored yet, and the pre-roll before them.
            window = (self._barge_frames + BARGE_IN_SLACK + 1) * self._frame
            self._pre_roll.resize(self._idle_pre_roll_s + window / CAPTURE_SAMPLE_RATE)
        else:
            self._watch_pending = np.zeros(0, np.float32)
            self._pre_roll.resize(self._idle_pre_roll_s)

    def open(self, timeout_s: float) -> bool:
        """Listen without the key until speech ends, or `timeout_s` without speech (M1-09).

        Returns False, doing nothing, while already listening. Raises `ValueError` unless
        `timeout_s` is shorter than `max_utterance_s`.
        """
        timeout = round(timeout_s * CAPTURE_SAMPLE_RATE)
        if not 0 < timeout < self._max_samples:
            raise ValueError("expected 0 < timeout_s < max_utterance_s")
        if self._state != "idle":
            return False
        self._pre_roll.take()  # Jarvis's own voice, not the person's
        self._listen([], timeout)
        self._skip = round(ECHO_GUARD_S * CAPTURE_SAMPLE_RATE)
        return True

    def _listen(
        self,
        pre_roll: list[AudioArray],
        timeout_samples: int,
        *,
        barged: bool = False,
        woken: bool = False,
    ) -> None:
        self._state = "listening"
        self._woken = woken
        self._wake_fresh = True  # what it hears next follows a gap
        self._wake_skip = 0  # the echo guard is spent listening (the follow-up window)
        self._skip = 0
        self._timeout_samples = timeout_samples
        self._blocks = pre_roll
        self._listened = 0
        self._started_at = datetime.now(UTC)
        self._started_monotonic = self._clock()
        if barged:
            # Already in speech, already scored: the detector goes on where the watch was.
            self._pending, self._watch_pending = self._watch_pending, np.zeros(0, np.float32)
            self._speaking = True
            self._speech_frames, self._silent_frames = self._barge_frames, 0
        else:
            self._detector.reset()
            self._pending = np.zeros(0, np.float32)
            self._speaking = False
            self._speech_frames = self._silent_frames = 0
        if self._live is not None:
            self._live.started()
            for block in self._blocks:
                self._live.recorded(block)
        if barged or woken:
            return  # barged: already scored; woken: the name is not the question
        for block in self._blocks:
            # A word started before the tap counts as speech. An end found inside the
            # pre-roll alone (pre_roll_s above end_silence_s) is ignored: what follows the
            # tap decides.
            self._score(block)

    def key_up(self) -> Recording | None:
        self._held = False
        return None  # the voice ends the utterance, not the key

    def audio(self, samples: AudioArray) -> Recording | None:
        if self._state == "idle":
            self._pre_roll.keep(samples)
            if self._watching and self._someone_speaks(samples):
                log.info("barge-in: speech over Jarvis")
                unscored = len(self._watch_pending) / CAPTURE_SAMPLE_RATE
                blocks = self._pre_roll.take(self._pre_roll_s + self._barged_s + unscored)
                self._listen(blocks, self._tap_timeout_samples, barged=True)
            elif self._heard_the_name(samples):
                # Never further back than the detector heard: not Jarvis's voice, nor the
                # echo guard after it.
                heard_s = self._wake_heard / CAPTURE_SAMPLE_RATE
                blocks = self._pre_roll.take(min(self._wake_pre_roll_s, heard_s))
                self._listen(blocks, self._wake_reply_samples, woken=True)
            return None
        if self._skip:
            dropped = min(self._skip, len(samples))
            self._skip -= dropped
            self._listened += dropped  # the window's time runs from `open`
            samples = samples[dropped:]
        kept = samples[: self._max_samples - self._listened]
        cut = self._score(kept)
        if cut is not None:
            self._record(kept[:cut])
            self._pre_roll.keep(kept[cut:])
            return self._finish(truncated=False, late_s=(len(kept) - cut) / CAPTURE_SAMPLE_RATE)
        self._record(kept)
        if self._listened >= self._max_samples:
            log.warning("utterance cut at max_utterance_s")
            return self._finish(truncated=True, late_s=0.0)
        if not self._speaking and self._listened >= self._timeout_samples:
            log.info("no speech: listening closed")
            self._state = "idle"
            self._blocks = []
            if self._live is not None:
                self._live.abandoned()
            if self._woken and self._on_name_alone is not None:
                self._on_name_alone()
        return None

    def _someone_speaks(self, samples: AudioArray) -> bool:
        """Score the frames `samples` completes while Jarvis speaks; True on a barge-in."""
        pending = np.concatenate([self._watch_pending, samples])
        frames = len(pending) // self._frame
        for index in range(frames):
            frame = pending[index * self._frame : (index + 1) * self._frame]
            loudness = float(np.sqrt(np.mean(np.square(frame))))
            speech = self._detector.probability(frame) >= self._threshold
            learnt = self._watched >= self._learn_frames
            jarvis = float(np.percentile(self._echo, ECHO_PERCENTILE)) if self._echo else 0.0
            over = learnt and speech and loudness > self._barge_margin * jarvis
            self._over.append(over)
            self._watched += 1
            # Learn from every frame at first, then from Jarvis's speech only: a pause in an
            # answer must not lower its level, and the person's frames must not raise it.
            if not learnt or (speech and not over):
                self._echo.append(loudness)
            if sum(self._over) >= self._barge_frames:
                first = self._over.index(True)
                self._barged_s = (len(self._over) - first) * self._frame / CAPTURE_SAMPLE_RATE
                self._watch_pending = pending[(index + 1) * self._frame :]
                self._over.clear()
                return True
        self._watch_pending = pending[frames * self._frame :]
        return False

    def _heard_the_name(self, samples: AudioArray) -> bool:
        """Score the wake-word frames `samples` completes while idle; True when it is heard."""
        if self._wake is None or self._jarvis_speaking:
            return False
        if self._wake_skip:
            dropped = min(self._wake_skip, len(samples))
            self._wake_skip -= dropped
            samples = samples[dropped:]
        if self._wake_fresh:
            self._wake.reset()
            self._wake_pending = np.zeros(0, np.float32)
            self._wake_fresh = False
            self._wake_heard = 0
        self._wake_heard += len(samples)
        frame = self._wake.frame_samples
        pending = np.concatenate([self._wake_pending, samples])
        frames = len(pending) // frame
        for index in range(frames):
            score = self._wake.score(pending[index * frame : (index + 1) * frame])
            if score >= self._wake_threshold:
                log.info("wake word heard (score %.4f)", score)
                self._wake_pending = np.zeros(0, np.float32)
                if self._on_wake is not None:
                    self._on_wake(score)
                return True
        self._wake_pending = pending[frames * frame :]
        return False

    def _record(self, samples: AudioArray) -> None:
        self._blocks.append(samples)
        self._listened += len(samples)
        if self._live is not None:
            self._live.recorded(samples)

    def _score(self, samples: AudioArray) -> int | None:
        """Score the frames `samples` completes; where in `samples` the utterance ended, if so."""
        before = len(self._pending)
        pending = np.concatenate([self._pending, samples])
        frames = len(pending) // self._frame
        for index in range(frames):
            frame = pending[index * self._frame : (index + 1) * self._frame]
            if self._ends(self._detector.probability(frame)):
                self._pending = np.zeros(0, np.float32)
                return (index + 1) * self._frame - before
        self._pending = pending[frames * self._frame :]
        return None

    def _ends(self, probability: float) -> bool:
        if not self._speaking:
            if probability >= self._threshold:
                self._speaking = True
                self._speech_frames, self._silent_frames = 1, 0
            return False
        if probability >= self._low:
            self._speech_frames += self._silent_frames + 1
            self._silent_frames = 0
            return False
        self._silent_frames += 1
        if self._silent_frames < self._silence_frames:
            return False
        self._speaking = False
        if self._speech_frames < self._min_speech_frames:
            log.debug("sound shorter than min_utterance_s ignored")
            return False
        return True

    def _finish(self, *, truncated: bool, late_s: float) -> Recording:
        self._state = "idle"
        samples = np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
        self._blocks = []
        if self._live is not None:
            self._live.ended()
        return Recording(
            audio=AudioChunk(samples.astype(np.float32, copy=False), CAPTURE_SAMPLE_RATE),
            started_at=self._started_at,
            ended_at=datetime.now(UTC),
            ended_monotonic=self._clock() - late_s,
            started_monotonic=self._started_monotonic,
            truncated=truncated,
        )


def make_capture(
    settings: AudioSettings,
    detector: VoiceActivityDetector | None,
    *,
    clock: Callable[[], float],
    live: LiveAudio | None = None,
    wake_word: WakeWordDetector | None = None,
    wake: WakeWordSettings | None = None,
    on_wake: Callable[[float], None] | None = None,
    on_name_alone: Callable[[], None] | None = None,
) -> Capture:
    """The capture of `audio.mode`: the key ends utterances, or the voice does.

    In voice mode, `wake_word` also opens listening (M1-07), with the threshold, the
    pre-roll and the reply delay of `wake`; `on_name_alone` is called when no speech
    followed the name. Raises `ValueError` in voice mode without a detector.
    """
    if settings.mode == "push_to_talk":
        return PushToTalk(
            min_utterance_s=settings.min_utterance_s,
            max_utterance_s=settings.max_utterance_s,
            pre_roll_s=settings.pre_roll_s,
            clock=clock,
            live=live,
        )
    if detector is None:
        raise ValueError("audio.mode: voice needs a voice activity detector (audio.vad)")
    return EndOfSpeech(
        detector,
        end_silence_s=settings.end_silence_s,
        threshold=settings.vad_threshold,
        listen_timeout_s=settings.listen_timeout_s,
        min_utterance_s=settings.min_utterance_s,
        max_utterance_s=settings.max_utterance_s,
        pre_roll_s=settings.pre_roll_s,
        clock=clock,
        live=live,
        barge_in_s=settings.barge_in_s,
        barge_in_margin=settings.barge_in_margin,
        wake_word=wake_word,
        wake_threshold=_wake_threshold(wake_word, wake),
        wake_pre_roll_s=(wake or WakeWordSettings()).pre_roll_s,
        on_wake=on_wake,
        wake_reply_s=(wake or WakeWordSettings()).reply_after_s,
        on_name_alone=on_name_alone,
    )


def _wake_threshold(wake_word: WakeWordDetector | None, wake: WakeWordSettings | None) -> float:
    if wake is not None and wake.threshold is not None:
        return wake.threshold
    return wake_word.threshold if wake_word is not None else 1.0


def how_to_speak(settings: AudioSettings, then: str, *, wake_word: str | None = None) -> str:
    """The operator's instructions for `audio.mode` (English, not for the family)."""
    key = settings.push_to_talk_key
    if settings.mode == "voice":
        start = f'Say "{wake_word}" or tap {key}' if wake_word else f"Tap {key}"
        return f"{start} and speak; {settings.end_silence_s:g} s of silence ends it, {then}"
    return f"Hold {key}, speak, release; {then}"
