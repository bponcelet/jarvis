"""`jarvis eval speakers`: how well the speaker encoder tells synthetic voices apart
(ticket M3-02).

Each Kokoro voice says the sentences of `evals/speakers/fr.yaml`, in memory (ADR 0013),
once clean and once with generated noise at 10 dB. Two measures:

- **Identification:** for each sample, is the closest other sample (cosine) of the same
  voice? Clean samples are compared with the other clean ones; noisy ones with the clean
  ones, as when someone enrolled in quiet speaks over noise; never against its own
  clean version, which says the same words.
- **Equal error rate:** the threshold where as many same-voice pairs are refused as
  other-voice pairs accepted; and, at `speaker_id.threshold`, both rates.
- **Profiles (M3-04):** identification as a turn does it. Each sample is scored against
  every voice's profile (the mean of its 3 best cosines over the samples of the other
  sentences: no profile gains from the same words), then decided at
  `speaker_id.threshold` and `margin`: recognised, close, wrong, or missed (a guest).
  As a stranger, with its own voice left out, a sample must be a guest. Also the
  threshold where at most 1% of strangers pass, and the recognition there. Against 49
  voices, a stranger meets far more look-alikes than in a home: the same is measured
  on random households of 4 voices, at a few thresholds.

Kokoro's voices are few and very regular: these numbers are a signal, not a target. The
family session (M3-10) is the target.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import yaml

from jarvis.services.household.enrolment import BEST
from jarvis.services.voice_hub.speakers import Outcome, decide
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE
from jarvis.shared.events import Role
from jarvis.wakeword import synthetic

Floats = npt.NDArray[np.float32]

SENTENCES = Path(__file__).resolve().parents[3] / "evals" / "speakers" / "fr.yaml"
RESULTS = SENTENCES.parents[1] / "results" / "speakers.md"
PROFILE_RESULTS = RESULTS.with_name("speaker-identification.md")  # beside RESULTS
NOISE_SNR_DB = 10.0
STRANGERS_ACCEPTED = 0.01  # the rate the suggested threshold allows
HOUSEHOLD = 4  # voices per random household
HOUSEHOLDS = 400
SWEEP = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75)
ANY_ROLE: Role = "adult"  # roles only matter between close members, not measured here
# One speaker under two names in Kokoro (style vectors correlated at 0.97, M1-07): only
# the first name of each is kept, or "another voice" would be the same person.
SAME_SPEAKER = ("pm_alex", "pf_dora", "em_santa", "pm_santa")
VOICES = tuple(voice for voice in synthetic.VOICES if voice not in SAME_SPEAKER)


def load_sentences(path: Path = SENTENCES) -> list[str]:
    try:
        sentences = yaml.safe_load(path.read_text(encoding="utf-8"))["sentences"]
    except (yaml.YAMLError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}: not a YAML file with `sentences` ({exc})") from exc
    if (
        not isinstance(sentences, list)
        or not sentences
        or not all(isinstance(s, str) and s.strip() for s in sentences)
    ):
        raise ValueError(f"{path}: `sentences` must be a list of sentences")
    return list(sentences)


@dataclass(frozen=True)
class Condition:
    name: str
    identified: int  # samples whose closest sample is of their voice
    samples: int
    eer: float  # equal error rate
    eer_threshold: float
    false_rejects: float  # same-voice pairs under `threshold`
    false_accepts: float  # other-voice pairs at or over it

    @property
    def identification(self) -> float:
        return self.identified / self.samples if self.samples else 0.0


@dataclass(frozen=True)
class HouseholdPoint:
    """On random households: members' samples recognised, strangers' taken for one."""

    threshold: float
    recognised: float
    strangers: float
    wrong: float  # members' samples taken for another member


@dataclass(frozen=True)
class Profiles:
    """Samples identified against the voices' profiles, as a turn is (M3-04)."""

    name: str
    probes: int
    recognised: int  # its own voice, over the threshold and ahead by the margin
    close: int  # its own voice first, within the margin of another
    wrong: int  # another voice taken
    missed: int  # under the threshold: a guest
    strangers_accepted: int  # its own voice left out, another voice taken (or close)
    eer: float  # own-profile scores against the best other profile's
    eer_threshold: float
    suggested: float  # the lowest threshold where at most 1% of strangers pass
    recognised_at_suggested: int
    households: tuple[HouseholdPoint, ...]  # at the run's threshold, then at SWEEP

    def rate(self, count: int) -> float:
        return count / self.probes if self.probes else 0.0


@dataclass
class SpeakersRun:
    model: str
    voices: int
    sentences: int
    threshold: float
    clean: Condition
    noisy: Condition
    embed_ms: float  # median, per sample
    seconds: float  # median sample length
    margin: float
    clean_profiles: Profiles
    noisy_profiles: Profiles
    worst: list[tuple[str, float]] = field(default_factory=list)  # voice, clean identification


def add_noise(samples: Floats, rng: np.random.Generator, snr_db: float = NOISE_SNR_DB) -> Floats:
    """White noise at `snr_db` below the speech's power: generated, never recorded."""
    power = float(np.mean(samples.astype(np.float64) ** 2))
    noise = rng.standard_normal(len(samples)) * np.sqrt(power / 10 ** (snr_db / 10))
    noisy: Floats = (samples + noise).astype(np.float32)
    return noisy


def equal_error_rate(same: Sequence[float], other: Sequence[float]) -> tuple[float, float]:
    """The rate where refusing same-voice pairs equals accepting other-voice ones, and its
    threshold (a pair is accepted at or over the threshold)."""
    same_scores, other_scores = np.sort(np.asarray(same)), np.sort(np.asarray(other))
    best = (1.0, 0.0)
    gap = 2.0
    for threshold in np.unique(np.concatenate([same_scores, other_scores])):
        rejected = np.searchsorted(same_scores, threshold, side="left") / len(same_scores)
        accepted = 1 - np.searchsorted(other_scores, threshold, side="left") / len(other_scores)
        if abs(rejected - accepted) < gap:
            gap = abs(rejected - accepted)
            best = (float((rejected + accepted) / 2), float(threshold))
    return best


def measure(
    name: str,
    probes: Floats,
    probe_voices: Sequence[str],
    enrolled: Floats,
    enrolled_voices: Sequence[str],
    threshold: float,
    *,
    same_set: bool,
) -> tuple[Condition, dict[str, float]]:
    """Identification and error rates of `probes` against `enrolled` (unit vectors).
    With `same_set`, probe i and enrolled sample i are the same utterance (itself, or its
    clean version) and are never compared."""
    scores = probes @ enrolled.T
    if same_set:
        np.fill_diagonal(scores, -np.inf)
    probe_names, enrolled_names = np.asarray(probe_voices), np.asarray(enrolled_voices)
    closest = enrolled_names[np.argmax(scores, axis=1)]
    hits = closest == probe_names
    per_voice = {voice: float(np.mean(hits[probe_names == voice])) for voice in set(probe_voices)}
    match = probe_names[:, None] == enrolled_names[None, :]
    valid = np.isfinite(scores)
    same, other = scores[match & valid], scores[~match & valid]
    nan = float("nan")  # no pair of that kind: nothing to measure
    eer, at = (
        equal_error_rate(same.tolist(), other.tolist()) if len(same) and len(other) else (nan, nan)
    )
    condition = Condition(
        name,
        int(hits.sum()),
        len(probes),
        eer,
        at,
        float(np.mean(same < threshold)) if len(same) else nan,
        float(np.mean(other >= threshold)) if len(other) else nan,
    )
    return condition, per_voice


def profile_scores(
    probes: Floats,
    enrolled: Floats,
    voices: Sequence[str],
    *,
    same_set: bool,
    sentences: Sequence[int] | None = None,
) -> tuple[npt.NDArray[np.float64], list[str]]:
    """Each probe's score against each voice's profile: the mean of its `BEST` highest
    cosines with that voice's enrolled samples. With `same_set`, probe i never meets
    enrolled sample i (itself, or its clean version). With `sentences` (each sample's
    sentence), a probe meets no sample of its own sentence, in any voice: no profile
    gains from saying the same words, as at home, where requests are not the enrolment's
    sentences."""
    scores = (probes @ enrolled.T).astype(np.float64)
    if same_set:
        np.fill_diagonal(scores, -np.inf)
    if sentences is not None:
        said = np.asarray(sentences)
        scores[said[:, None] == said[None, :]] = -np.inf
    names = np.asarray(voices)
    order = sorted(set(voices))
    profiles = np.empty((len(probes), len(order)))
    for column, voice in enumerate(order):
        best = -np.sort(-scores[:, names == voice], axis=1)[:, :BEST]
        profiles[:, column] = np.nanmean(np.where(np.isfinite(best), best, np.nan), axis=1)
    return profiles, order


def households(
    profiles: npt.NDArray[np.float64],
    own: npt.NDArray[np.int_],
    margin: float,
    thresholds: Sequence[float],
    *,
    size: int = HOUSEHOLD,
    count: int = HOUSEHOLDS,
    seed: int = 3,
) -> tuple[HouseholdPoint, ...]:
    """Each sample against random households of `size` voices, decided as a turn is: a
    member's sample must be recognised as them; a stranger's must stay a guest."""
    rng = np.random.default_rng(seed)
    voices = profiles.shape[1]
    size = min(size, voices)
    picks = [rng.choice(voices, size, replace=False) for _ in range(count)]
    points = []
    for threshold in thresholds:
        recognised = wrong = members = taken = strangers = 0
        for pick in picks:
            scores = profiles[:, pick]
            ranked = -np.sort(-scores, axis=1)
            best = ranked[:, 0]
            second = ranked[:, 1] if size > 1 else np.full(len(best), -np.inf)
            chosen = pick[np.argmax(scores, axis=1)]
            member = np.isin(own, pick)
            passes = best >= threshold
            ahead = passes & (best - second > margin)  # as `decide`: within it is close
            recognised += int(np.sum(member & ahead & (chosen == own)))
            wrong += int(np.sum(member & ahead & (chosen != own)))
            members += int(np.sum(member))
            taken += int(np.sum(~member & passes))
            strangers += int(np.sum(~member))
        points.append(
            HouseholdPoint(
                float(threshold),
                recognised / members if members else 0.0,
                taken / strangers if strangers else 0.0,
                wrong / members if members else 0.0,
            )
        )
    return tuple(points)


def identify_profiles(
    name: str,
    probes: Floats,
    enrolled: Floats,
    voices: Sequence[str],
    threshold: float,
    margin: float,
    *,
    same_set: bool,
    sentences: Sequence[int] | None = None,
) -> Profiles:
    profiles, order = profile_scores(
        probes, enrolled, voices, same_set=same_set, sentences=sentences
    )
    own = np.asarray([order.index(voice) for voice in voices], dtype=np.int_)
    others = profiles.copy()
    others[np.arange(len(own)), own] = -np.inf
    stranger_best = others.max(axis=1)

    def counts(at: float) -> dict[Outcome | str, int]:
        found: dict[Outcome | str, int] = {}
        for row, mine in zip(profiles, own, strict=True):
            scores = {voice: (ANY_ROLE, float(row[j])) for j, voice in enumerate(order)}
            identity = decide(scores, threshold=at, margin=margin)
            key: Outcome | str = identity.outcome
            if identity.outcome is Outcome.RECOGNISED and identity.profile_id != order[int(mine)]:
                key = "wrong"
            found[key] = found.get(key, 0) + 1
        return found

    at_threshold = counts(threshold)
    ranked = np.sort(stranger_best)[::-1]
    allowed = int(np.floor(STRANGERS_ACCEPTED * len(ranked)))
    suggested = float(ranked[allowed]) + 1e-6 if allowed < len(ranked) else -1.0
    own_scores = profiles[np.arange(len(own)), own]
    eer, eer_threshold = equal_error_rate(own_scores.tolist(), stranger_best.tolist())
    strangers = 0
    for row, mine in zip(profiles, own, strict=True):
        scores = {voice: (ANY_ROLE, float(row[j])) for j, voice in enumerate(order) if j != mine}
        if decide(scores, threshold=threshold, margin=margin).outcome is not Outcome.UNKNOWN:
            strangers += 1
    return Profiles(
        name,
        len(probes),
        at_threshold.get(Outcome.RECOGNISED, 0),
        at_threshold.get(Outcome.CLOSE, 0),
        at_threshold.get("wrong", 0),
        at_threshold.get(Outcome.UNKNOWN, 0),
        strangers,
        eer,
        eer_threshold,
        suggested,
        counts(suggested).get(Outcome.RECOGNISED, 0),
        households(profiles, own, margin, (threshold, *SWEEP)),
    )


Render = Callable[[str, str], Floats]  # (voice, sentence) -> 16 kHz samples
Embed = Callable[[Floats], Awaitable[Floats]]


async def run_speakers(
    render: Render,
    embed: Embed,
    sentences: Sequence[str],
    *,
    voices: Sequence[str] = VOICES,
    threshold: float,
    model: str,
    margin: float = 0.1,
    seed: int = 7,
    progress: Callable[[str], None] = lambda line: None,
) -> SpeakersRun:
    rng = np.random.default_rng(seed)
    clean: list[Floats] = []
    noisy: list[Floats] = []
    names: list[str] = []
    times: list[float] = []
    lengths: list[float] = []
    for index, voice in enumerate(voices, 1):
        for sentence in sentences:
            audio = render(voice, sentence)
            lengths.append(len(audio) / CAPTURE_SAMPLE_RATE)
            started = time.perf_counter()
            clean.append(await embed(audio))
            times.append((time.perf_counter() - started) * 1000)
            noisy.append(await embed(add_noise(audio, rng)))
            names.append(voice)
        if index % 10 == 0 or index == len(voices):
            progress(f"{index}/{len(voices)} voices")
    enrolled = np.stack(clean)
    clean_condition, per_voice = measure(
        "clean", enrolled, names, enrolled, names, threshold, same_set=True
    )
    # Never against its own clean version: the same words, an easy match.
    noisy_probes = np.stack(noisy)
    noisy_condition, _ = measure(
        "noisy", noisy_probes, names, enrolled, names, threshold, same_set=True
    )
    said = [index % len(sentences) for index in range(len(names))]  # voice by voice
    clean_profiles = identify_profiles(
        "clean", enrolled, enrolled, names, threshold, margin, same_set=True, sentences=said
    )
    noisy_profiles = identify_profiles(
        "noisy", noisy_probes, enrolled, names, threshold, margin, same_set=True, sentences=said
    )
    worst = sorted(per_voice.items(), key=lambda item: (item[1], item[0]))[:5]
    return SpeakersRun(
        model,
        len(voices),
        len(sentences),
        threshold,
        clean_condition,
        noisy_condition,
        float(np.median(times)),
        float(np.median(lengths)),
        margin,
        clean_profiles,
        noisy_profiles,
        [(voice, rate) for voice, rate in worst if rate < 1.0],
    )


def report(run: SpeakersRun) -> str:
    lines = [
        f"{run.voices} voices x {run.sentences} sentences ({run.seconds:.1f} s median), "
        f"embedding {run.embed_ms:.1f} ms median"
    ]
    for condition in (run.clean, run.noisy):
        lines.append(
            f"{condition.name}: identified {condition.identified}/{condition.samples} "
            f"({condition.identification:.1%}); equal error rate {condition.eer:.1%} at "
            f"{condition.eer_threshold:.2f}; at {run.threshold:.2f}: "
            f"{condition.false_rejects:.1%} of same-voice pairs refused, "
            f"{condition.false_accepts:.1%} of other-voice pairs accepted"
        )
    for found in (run.clean_profiles, run.noisy_profiles):
        lines.append(
            f"{found.name} profiles at {run.threshold:.2f} (margin {run.margin:.2f}): "
            f"recognised {found.rate(found.recognised):.1%}, close {found.rate(found.close):.1%}, "
            f"wrong {found.rate(found.wrong):.1%}, missed {found.rate(found.missed):.1%}; "
            f"strangers taken for a voice {found.rate(found.strangers_accepted):.1%}; "
            f"EER {found.eer:.1%} at {found.eer_threshold:.2f}; at most 1% of strangers from "
            f"{found.suggested:.2f}, recognising {found.rate(found.recognised_at_suggested):.1%}"
        )
        lines.append(
            f"  households of {HOUSEHOLD} (members recognised / strangers taken): "
            + ", ".join(
                f"{point.threshold:.2f} {point.recognised:.1%} / {point.strangers:.2%} "
                f"(wrong {point.wrong:.1%})"
                for point in found.households[1:]
            )
        )
    if run.worst:
        lines.append("hardest voices: " + ", ".join(f"{v} {r:.0%}" for v, r in run.worst))
    return "\n".join(lines)


def save(run: SpeakersRun, path: Path = RESULTS) -> Path:
    """One line per run in a Markdown table, as the other suites; the details in JSON."""
    if not path.exists():
        path.write_text(
            "# Speaker embeddings (M3-02)\n\n"
            "`jarvis eval speakers`: Kokoro voices say the same sentences, clean and with "
            "white noise at 10 dB, in memory. *Identified*: the closest other sample is of "
            "the same voice (noisy samples against the clean ones). *EER*: equal error rate "
            "over all pairs. *At threshold*: same-voice pairs refused / other-voice pairs "
            "accepted at `speaker_id.threshold`. A signal, not a target: the family session "
            "(M3-10) is the target.\n\n"
            "| Date (UTC) | Model | Voices | Sentences | Clean identified | Clean EER "
            "| Noisy identified | Noisy EER | Threshold | Clean at threshold "
            "| Noisy at threshold | Embedding (median) |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
            encoding="utf-8",
        )
    now = datetime.now(UTC)
    clean, noisy = run.clean, run.noisy
    with path.open("a", encoding="utf-8") as file:
        file.write(
            f"| {now:%Y-%m-%dT%H:%M} | {run.model} | {run.voices} | {run.sentences} "
            f"| {clean.identification:.1%} | {clean.eer:.1%} at {clean.eer_threshold:.2f} "
            f"| {noisy.identification:.1%} | {noisy.eer:.1%} at {noisy.eer_threshold:.2f} "
            f"| {run.threshold:.2f} "
            f"| {clean.false_rejects:.1%} / {clean.false_accepts:.1%} "
            f"| {noisy.false_rejects:.1%} / {noisy.false_accepts:.1%} "
            f"| {run.embed_ms:.1f} ms |\n"
        )
    profiles = path.with_name(PROFILE_RESULTS.name)
    if not profiles.exists():
        profiles.write_text(
            "# Speaker identification on synthetic voices (M3-04)\n\n"
            "`jarvis eval speakers`: each Kokoro sample against every voice's profile (the "
            "mean of its 3 best cosines over the other sentences' samples), decided as a "
            "turn is. "
            "*Recognised / close / wrong / missed*: at the threshold and margin. *Strangers*: "
            "with its own voice left out, a voice taken for it. *1% strangers*: the lowest "
            "threshold where at most 1% of strangers pass, and the recognition there. A "
            "signal: the family session (`jarvis eval speakers --live`) calibrates. "
            f"*Household of {HOUSEHOLD}*: the same on {HOUSEHOLDS} random households of "
            f"{HOUSEHOLD} voices, at the threshold: members recognised / strangers taken "
            "/ members taken for another."
            "\n\n"
            "| Date (UTC) | Model | Voices | Threshold | Margin | Condition "
            "| Recognised | Close | Wrong | Missed | Strangers | EER "
            f"| 1% strangers from | Recognised there | Household of {HOUSEHOLD} |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- "
            "| --- | --- |\n",
            encoding="utf-8",
        )
    with profiles.open("a", encoding="utf-8") as file:
        for found in (run.clean_profiles, run.noisy_profiles):
            file.write(
                f"| {now:%Y-%m-%dT%H:%M} | {run.model} | {run.voices} | {run.threshold:.2f} "
                f"| {run.margin:.2f} | {found.name} | {found.rate(found.recognised):.1%} "
                f"| {found.rate(found.close):.1%} | {found.rate(found.wrong):.1%} "
                f"| {found.rate(found.missed):.1%} "
                f"| {found.rate(found.strangers_accepted):.1%} "
                f"| {found.eer:.1%} at {found.eer_threshold:.2f} | {found.suggested:.2f} "
                f"| {found.rate(found.recognised_at_suggested):.1%} "
                f"| {found.households[0].recognised:.1%} / {found.households[0].strangers:.2%} "
                f"/ {found.households[0].wrong:.1%} |\n"
            )
    details = path.with_name(f"speakers-{now:%Y%m%dT%H%M%S}.json")
    details.write_text(json.dumps(asdict(run), indent=2), encoding="utf-8")
    return path
