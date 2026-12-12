"""Who is speaking: a turn's voice against the household's voiceprints (ticket M3-04).

A profile's score is the mean of its 3 best cosine similarities with the turn's
embedding (as enrolment scores a sample, M3-03). The best profile is the speaker if its
score passes `speaker_id.threshold` and leads the second by `speaker_id.margin`. Below
the threshold, the turn is a guest's. Within the margin, it takes the less privileged
of the two roles, with no profile: neither person's facts, history or ownership.

Every failure fails closed, to a guest: unreadable voiceprints, an encoder that is
unavailable or crashes. Only a household where nobody is enrolled keeps the role a turn
had before M3 (`role` None: `policy`'s default role). The embedding stays in memory, in
the `Identity`, for the turn that needs it ("qui me parle ?"); it is never stored.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

from jarvis.services.household.enrolment import score
from jarvis.services.household.store import EnrolledVoice
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import AudioChunk, SpeakerEncoder
from jarvis.shared.events import Role

log = logging.getLogger(__name__)

# From the least privileged role to the most: two close voices get the lower one.
ROLES_BY_PRIVILEGE: tuple[Role, ...] = ("guest", "child", "teen", "adult", "parent")


def less_privileged(first: Role, second: Role) -> Role:
    return min(first, second, key=ROLES_BY_PRIVILEGE.index)


class Outcome(enum.StrEnum):
    RECOGNISED = "recognised"  # one member: over the threshold, ahead by the margin
    CLOSE = "close"  # two members within the margin: the less privileged role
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


def clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def decide(
    scores: Mapping[str, tuple[Role, float]], *, threshold: float, margin: float
) -> Identity:
    """The identity given each profile's (role, score). No profile: nobody enrolled."""
    ranked = sorted(scores.items(), key=lambda item: (-item[1][1], item[0]))
    if not ranked:
        return Identity(Outcome.NOBODY_ENROLLED, None, None, 0.0)
    best_id, (best_role, best) = ranked[0]
    if best < threshold:
        return Identity(Outcome.UNKNOWN, None, "guest", clamp(best))
    if len(ranked) > 1:
        second_role, second = ranked[1][1]
        if best - second < margin:
            return Identity(
                Outcome.CLOSE, None, less_privileged(best_role, second_role), clamp(best)
            )
    return Identity(Outcome.RECOGNISED, best_id, best_role, clamp(best))


Voices = Callable[[], Mapping[str, EnrolledVoice] | None]  # None: unreadable


class SpeakerIdentifier:
    """Identifies the speaker of a turn's audio. `voices` gives the members' voiceprints
    of the encoder's model at each call (`Household.voices`)."""

    def __init__(
        self, encoder: SpeakerEncoder, voices: Voices, settings: SpeakerIdSettings
    ) -> None:
        self._encoder = encoder
        self._voices = voices
        self._settings = settings

    async def identify(self, audio: AudioChunk, speech_s: float) -> Identity:
        """`speech_s`: the speech the voice activity detector heard in `audio`."""
        voices = self._voices()
        if voices is None:
            return Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)
        if not voices:
            return Identity(Outcome.NOBODY_ENROLLED, None, None, 0.0)
        if speech_s < self._settings.min_turn_speech_s:
            return Identity(Outcome.TOO_SHORT, None, "guest", 0.0)
        try:
            vector = await self._encoder.embed(audio)
        except Exception as exc:  # the turn goes on, as a guest's
            log.warning("speaker not identified (%s): a guest", type(exc).__name__)
            return Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)
        scores = {
            profile_id: (voice.role, score(vector, list(voice.vectors)))
            for profile_id, voice in voices.items()
        }
        identity = decide(scores, threshold=self._settings.threshold, margin=self._settings.margin)
        return replace(identity, vector=vector)
