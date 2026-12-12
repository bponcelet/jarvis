"""Voice enrolment: a family member reads a few sentences, and only their voiceprints
are kept (ticket M3-03, F03).

The audio of each sentence is measured and embedded in memory, then dropped (AGENTS
rule 4). Samples are checked one by one, the person repeats a sentence when one is not
good enough, and the finished enrolment is stored in one transaction
(`Household.enrol`).
"""

from __future__ import annotations

import enum
import math
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import numpy as np
import numpy.typing as npt
import yaml

from jarvis.services.household.store import Household, NewVoiceprint, Profile
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioChunk,
    SpeakerEncoder,
    VoiceActivityDetector,
)
from jarvis.shared.i18n import LOCALES_DIR, t

Vector = npt.NDArray[np.float32]
BEST = 3  # a profile's score: the mean of its best similarities (technical spec, M3-04)
# Other voices since the last kept sample before acting: with stored samples (perhaps
# from another microphone or room), the enrolment stops and points to `--reset`;
# without, the samples kept so far may be the odd ones, and it starts again.
MAX_VOICE_REFUSALS = 3


class EnrolmentStopped(Exception):
    """The enrolment stopped without storing anything; the person was told why."""


QUALITY_MAX_DB = 60.0


def score(vector: Vector, prints: Sequence[Vector], best: int = BEST) -> float:
    """How close `vector` is to a set of voiceprints: the mean of its `best` highest
    cosine similarities (vectors are unit length). -1 with no voiceprint."""
    if not prints:
        return -1.0
    similarities = np.sort(np.stack(prints) @ vector)[::-1]
    return float(np.mean(similarities[:best]))


@dataclass(frozen=True)
class Measured:
    """What the voice activity detector heard in one sample."""

    duration_s: float
    speech_s: float
    level_dbfs: float  # RMS of the speech frames; -inf without speech
    quality: float  # speech over the quietest frames (the room), in dB, 0 to 60


def measure(
    samples: npt.NDArray[np.float32], vad: VoiceActivityDetector, threshold: float
) -> Measured:
    """Speech length, speech level and signal-to-noise estimate of a sample."""
    size = vad.frame_samples
    frames = [samples[i : i + size] for i in range(0, len(samples) - size + 1, size)]
    vad.reset()
    speech = [frame for frame in frames if vad.probability(frame) >= threshold]
    vad.reset()
    duration_s = len(samples) / CAPTURE_SAMPLE_RATE
    if not speech:
        return Measured(duration_s, 0.0, -math.inf, 0.0)
    level = _dbfs(np.concatenate(speech))
    floor = float(np.percentile([_dbfs(frame) for frame in frames], 10))
    quality = min(max(level - floor, 0.0), QUALITY_MAX_DB)
    return Measured(duration_s, len(speech) * size / CAPTURE_SAMPLE_RATE, level, quality)


def _dbfs(samples: npt.NDArray[np.float32]) -> float:
    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    return 20 * math.log10(max(rms, 1e-10))


class Problem(enum.StrEnum):
    """Why a sample is not kept; each has a message `enrol.<value>` in the locales."""

    TOO_SHORT = "too_short"
    TOO_QUIET = "too_quiet"
    NOT_THE_SAME_VOICE = "not_the_same_voice"
    FIRST_TWO_DIFFER = "first_two_differ"  # both dropped: start again


@dataclass
class Enrolment:
    """The samples of one enrolment, checked as they come.

    `existing`: the person's voiceprints of the same model (none after `--reset`);
    `others`: the other members' voiceprints of the same model, by profile id.
    """

    settings: SpeakerIdSettings
    existing: list[Vector] = field(default_factory=list)
    others: Mapping[str, Sequence[Vector]] = field(default_factory=dict)
    accepted: list[tuple[Vector, Measured]] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return len(self.accepted) >= self.settings.enrol_samples

    def check_sound(self, measured: Measured) -> Problem | None:
        """Enough speech, loud enough: checked before embedding."""
        if measured.speech_s < self.settings.min_speech_s:
            return Problem.TOO_SHORT
        if measured.level_dbfs < self.settings.min_speech_dbfs:
            return Problem.TOO_QUIET
        return None

    def offer(self, vector: Vector, measured: Measured) -> Problem | None:
        """Keep the sample, or say what is wrong with it."""
        if (problem := self.check_sound(measured)) is not None:
            return problem
        references = [*self.existing, *(kept for kept, _ in self.accepted)]
        bar = self.settings.enrol_threshold
        if len(references) == 1:
            # The first two must agree: either could be someone else's.
            if float(references[0] @ vector) < bar:
                if self.existing:
                    return Problem.NOT_THE_SAME_VOICE
                self.accepted.clear()
                return Problem.FIRST_TWO_DIFFER
        elif references and score(vector, references) < bar:
            return Problem.NOT_THE_SAME_VOICE
        self.accepted.append((vector, measured))
        return None

    def too_close(self) -> list[str]:
        """Other members a new sample is about as close to as to the person's own
        samples (within `speaker_id.margin`): their pair needs more samples."""
        mine = [*self.existing, *(kept for kept, _ in self.accepted)]
        close: list[str] = []
        for profile_id, prints in self.others.items():
            for index, (vector, _) in enumerate(self.accepted):
                own = [v for i, v in enumerate(mine) if i != len(self.existing) + index]
                if prints and score(vector, prints) > score(vector, own) - self.settings.margin:
                    close.append(profile_id)
                    break
        return close

    def voiceprints(self) -> list[NewVoiceprint]:
        return [NewVoiceprint(vector, m.duration_s, m.quality) for vector, m in self.accepted]


def load_sentences(lang: str, root: Path = LOCALES_DIR, file: str = "enrol.yaml") -> list[str]:
    """The sentences read at enrolment, from `locales/<lang>/enrol.yaml`; or another
    file's (the family session's requests, `speaker_session.yaml`)."""
    path = root / lang / file
    try:
        sentences = yaml.safe_load(path.read_text(encoding="utf-8"))["sentences"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}: no `sentences` to read ({exc})") from exc
    if not isinstance(sentences, list) or not all(
        isinstance(s, str) and s.strip() for s in sentences
    ):
        raise ValueError(f"{path}: `sentences` must be a list of sentences")
    return sentences


Recordings = AsyncIterator[AudioChunk]


async def run_enrolment(
    home: Household,
    profile: Profile,
    *,
    settings: SpeakerIdSettings,
    encoder: SpeakerEncoder,
    vad: VoiceActivityDetector,
    vad_threshold: float,
    recordings: Recordings,
    sentences: Sequence[str],
    how: str,
    out: TextIO,
    reset: bool = False,
    lang: str | None = None,
) -> int:
    """Run one enrolment to the end; returns the voiceprints the profile now has.

    Every line shown comes from the locales, in the profile's language. `recordings`
    yields one utterance per sentence read; each is dropped once embedded. Raises
    `EnrolmentStopped`, storing nothing, when samples are stored already and
    `MAX_VOICE_REFUSALS` other voices come before a sample is kept.
    """
    lang = lang or profile.lang
    model = encoder.model_id

    def say(key: str, **params: object) -> None:
        print(t(key, lang, **params), file=out, flush=True)

    prints = home.voiceprints()
    mine = [p for p in prints if p.profile_id == profile.id]
    if any(p.model != model for p in mine) and not reset:
        say("enrol.model_changed")
    others: dict[str, list[Vector]] = {}
    for print_ in prints:
        if print_.profile_id != profile.id and print_.model == model:
            others.setdefault(print_.profile_id, []).append(print_.vector)
    existing = [] if reset else [p.vector for p in mine if p.model == model]
    enrolment = Enrolment(settings, existing, others)

    say("enrol.start", name=profile.name, count=settings.enrol_samples, how=how)
    index = 0
    refusals = 0
    while not enrolment.done:
        sentence = sentences[index % len(sentences)]
        say("enrol.read", number=len(enrolment.accepted) + 1, count=settings.enrol_samples)
        say("enrol.sentence", sentence=sentence)
        audio = await anext(recordings)
        measured = measure(audio.samples, vad, vad_threshold)
        problem = enrolment.check_sound(measured)
        vector = await encoder.embed(audio) if problem is None else None
        del audio  # measured and embedded: nothing here keeps the audio (AGENTS rule 4)
        if vector is not None:
            problem = enrolment.offer(vector, measured)
        if problem is Problem.NOT_THE_SAME_VOICE:
            refusals += 1  # a too short or too quiet sample in between does not reset it
        if refusals >= MAX_VOICE_REFUSALS:
            if existing:
                say("enrol.give_up", name=profile.name)
                raise EnrolmentStopped
            enrolment.accepted.clear()  # the kept ones may be the odd ones out
            refusals, index = 0, 0
            say("enrol.start_again")
            continue
        if problem is not None:
            say(f"enrol.{problem}")
            if problem is Problem.FIRST_TWO_DIFFER:
                index = 0  # from the first sentence again, as the message says
            continue
        say("enrol.kept")
        index += 1
        refusals = 0

    names = {p.id: p.name for p in home.profiles()}
    count = home.enrol(
        profile.id,
        enrolment.voiceprints(),
        model=model,
        keep=settings.max_voiceprints,
        reset=reset,
    )
    say("enrol.done", name=profile.name, count=count)
    for profile_id in enrolment.too_close():
        if (other := names.get(profile_id)) is not None:
            say("enrol.too_close", name=profile.name, other=other)
    return count
