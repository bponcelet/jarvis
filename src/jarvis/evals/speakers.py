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

from jarvis.shared.engines import CAPTURE_SAMPLE_RATE
from jarvis.wakeword import synthetic

Floats = npt.NDArray[np.float32]

SENTENCES = Path(__file__).resolve().parents[3] / "evals" / "speakers" / "fr.yaml"
RESULTS = SENTENCES.parents[1] / "results" / "speakers.md"
NOISE_SNR_DB = 10.0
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
    noisy_condition, _ = measure(
        "noisy", np.stack(noisy), names, enrolled, names, threshold, same_set=True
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
    details = path.with_name(f"speakers-{now:%Y%m%dT%H%M%S}.json")
    details.write_text(json.dumps(asdict(run), indent=2), encoding="utf-8")
    return path
