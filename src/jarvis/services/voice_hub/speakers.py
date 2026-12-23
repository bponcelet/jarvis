"""Who is speaking: a turn's voice against the household's voiceprints (ticket M3-04).

A profile's score is the mean of its 3 best cosine similarities with the turn's
embedding (as enrolment scores a sample, M3-03). The best profile is the speaker if its
score passes `speaker_id.threshold` and leads every other by more than
`speaker_id.margin`. Below the threshold, the turn is a guest's. Within the margin, it
takes the least privileged role of the profiles that close, with no profile: neither
person's facts, history or ownership.

Every failure fails closed, to a guest: unreadable or damaged voiceprints, an encoder
that is unavailable or crashes, a member whose voiceprints are of another model (they
must enrol again: their voice could be taken for another member's). Only a household
where nobody is enrolled keeps the role a turn had before M3 (`role` None: `policy`'s
default role). The embedding stays in memory, in the `Identity`, for the turn that
needs it ("qui me parle ?"); it is never stored.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import math
import re
import threading
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

from jarvis.services.household.enrolment import Measured, measure, score
from jarvis.services.household.store import Household, HouseholdVoices
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import AudioChunk, SpeakerEncoder, VoiceActivityDetector
from jarvis.shared.events import Role

log = logging.getLogger(__name__)

# From the least privileged role to the most: two close voices get the lower one.
ROLES_BY_PRIVILEGE: tuple[Role, ...] = ("guest", "child", "teen", "adult", "parent")


class Outcome(enum.StrEnum):
    RECOGNISED = "recognised"  # one member: over the threshold, ahead by the margin
    CLOSE = "close"  # members within the margin: the least privileged of their roles
    UNKNOWN = "unknown"  # no member over the threshold: a guest
    TOO_SHORT = "too_short"  # too little speech to tell ("oui", "stop"): a guest
    UNAVAILABLE = "unavailable"  # voiceprints or encoder failed: a guest
    NOBODY_ENROLLED = "nobody_enrolled"  # no voiceprint: the default role, as before M3


@dataclass(frozen=True)
class Identity:
    """Who spoke a turn. `profile_id` only when one member is recognised; `role` None
    only when nobody is enrolled (the turn keeps `policy`'s default role)."""

    outcome: Outcome
    profile_id: str | None
    role: Role | None
    confidence: float  # the best profile's score, clamped to [0, 1]; 0 when not measured
    vector: npt.NDArray[np.float32] | None = field(default=None, repr=False, compare=False)
    speech_s: float = 0.0  # the speech the voice activity detector heard in the turn
    close: tuple[str, ...] = ()  # CLOSE: the profiles within the margin, the best first

    def same_voice(self, other: npt.NDArray[np.float32] | None, threshold: float) -> bool:
        """Whether this turn's voice passes `threshold` against `other`, another turn's
        embedding; True when either was not embedded: nothing to compare (M3-04)."""
        if self.vector is None or other is None:
            return True
        return score(self.vector, [other]) >= threshold

    @property
    def scored(self) -> bool:
        """Whether the voice was compared with profiles; when it was not (too short,
        nobody enrolled, a failure), `confidence` is not a score."""
        return self.outcome in (Outcome.RECOGNISED, Outcome.CLOSE, Outcome.UNKNOWN)


def clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def decide(
    scores: Mapping[str, tuple[Role, float]], *, threshold: float, margin: float
) -> Identity:
    """The identity given each profile's (role, score). No profile: nobody enrolled.

    Every profile within `margin` of the best counts as close, not only the second: a
    child scoring near two adults gets the child's role. A score that is not a number
    (a damaged voiceprint) makes the turn a guest's."""
    if not scores:
        return Identity(Outcome.NOBODY_ENROLLED, None, None, 0.0)
    valid = [(profile, role, value) for profile, (role, value) in scores.items()]
    if not all(math.isfinite(value) for _, _, value in valid):
        return Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)
    best_id, best_role, best = max(valid, key=lambda item: (item[2], item[0]))
    if best < threshold:
        return Identity(Outcome.UNKNOWN, None, "guest", clamp(best))
    close = [
        (profile, role)
        for profile, role, value in valid
        if profile != best_id and best - value <= margin
    ]
    if close:
        role = min([best_role, *(role for _, role in close)], key=ROLES_BY_PRIVILEGE.index)
        ids = (best_id, *sorted(profile for profile, _ in close))
        return Identity(Outcome.CLOSE, None, role, clamp(best), close=ids)
    return Identity(Outcome.RECOGNISED, best_id, best_role, clamp(best))


def named(text: str, names: Mapping[str, str]) -> str | None:
    """The profile whose name `text` says, as a whole word, case and accents aside;
    None when it says none, or more than one (M3-04: the answer to "qui me parle ?")."""
    said = f" {_plain(text)} "
    found = {
        profile_id
        for profile_id, name in names.items()
        if (plain := _plain(name)) and f" {plain} " in said
    }
    return found.pop() if len(found) == 1 else None


def _plain(text: str) -> str:
    """Words only, lower case, without accents: "Jean-Marc" and "jean marc" match."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    bare = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"\w+", bare))


Voices = Callable[[], HouseholdVoices | None]  # None: unreadable


class SpeakerIdentifier:
    """Identifies the speaker of a turn's audio. `voices` gives the members' voiceprints
    of the encoder's model at each call: build it with `for_household`, which ties them
    to the encoder's model id."""

    def __init__(
        self, encoder: SpeakerEncoder, voices: Voices, settings: SpeakerIdSettings
    ) -> None:
        self._encoder = encoder
        self._voices = voices
        self._settings = settings
        self._told_to_enrol_again = False

    @classmethod
    def for_household(
        cls, encoder: SpeakerEncoder, household: Household, settings: SpeakerIdSettings
    ) -> SpeakerIdentifier:
        return cls(encoder, household.voices(encoder.model_id), settings)

    async def identify(self, audio: AudioChunk, speech_s: float) -> Identity:
        """`speech_s`: the speech the voice activity detector heard in `audio`. Never
        raises: whatever fails makes the turn a guest's."""
        try:
            return await self._identify(audio, speech_s)
        except Exception as exc:  # the turn goes on, as a guest's
            log.warning("speaker not identified (%s): a guest", type(exc).__name__)
            return Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)

    async def _identify(self, audio: AudioChunk, speech_s: float) -> Identity:
        voices = self._voices()
        if voices is None:
            return Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)
        if voices.other_model:  # a member to compare with is missing
            if not self._told_to_enrol_again:
                log.warning(
                    "a member's voiceprints are of another model: every voice is a guest "
                    "until they enrol again (jarvis profile list; jarvis enrol <name> --reset)"
                )
                self._told_to_enrol_again = True
            return Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)
        self._told_to_enrol_again = False  # told again after a later model change
        if not voices.members:
            return Identity(Outcome.NOBODY_ENROLLED, None, None, 0.0)
        if speech_s < self._settings.min_turn_speech_s:
            return Identity(Outcome.TOO_SHORT, None, "guest", 0.0)
        vector = await self._encoder.embed(audio)
        scores = {
            profile_id: (voice.role, score(vector, list(voice.vectors)))
            for profile_id, voice in voices.members.items()
        }
        identity = decide(scores, threshold=self._settings.threshold, margin=self._settings.margin)
        return replace(identity, vector=vector)


class TurnSpeaker:
    """Who spoke a turn, from its audio alone: the speech the voice activity detector
    hears in it, measured as enrolment does, then `SpeakerIdentifier`. Started with the
    transcription, on the same in-memory audio (M3-04).

    `vad` is its own: the capture's detector keeps the state of the live stream. One
    turn is measured at a time. Never raises: whatever fails makes the turn a guest's.
    """

    def __init__(
        self, identifier: SpeakerIdentifier, vad: VoiceActivityDetector, vad_threshold: float
    ) -> None:
        self._identifier = identifier
        self._vad = vad
        self._threshold = vad_threshold
        self._lock = asyncio.Lock()
        # A cancelled turn releases `_lock` while its thread may still be measuring: the
        # detector keeps state, so the thread holds it too.
        self._vad_lock = threading.Lock()

    async def __call__(self, audio: AudioChunk) -> Identity:
        try:
            async with self._lock:
                measured = await asyncio.to_thread(self._measure, audio)
        except Exception as exc:  # the turn goes on, as a guest's
            log.warning("speech not measured (%s): a guest", type(exc).__name__)
            return Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)
        identity = await self._identifier.identify(audio, measured.speech_s)
        return replace(identity, speech_s=measured.speech_s)

    def _measure(self, audio: AudioChunk) -> Measured:
        with self._vad_lock:
            return measure(audio.samples, self._vad, self._threshold)
