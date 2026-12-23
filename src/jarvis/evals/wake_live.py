"""`jarvis eval wake --live`: the wake word on a real voice and microphone (ticket M1-07).

Asked by Ben on 2026-12-15, after an evening where "Jarvis" was often missed. The
model was trained on synthetic voices only (ADR 0012); this session measures it where it
is used, with the same microphone and audio chain as `jarvis talk`.

Two parts, timed by the audio itself (80 ms frames):

1. The phrases of `locales/<lang>/wake_session.yaml`, each shown, then a window of
   `WINDOW_S` in which the person says it. The detector scores every frame; the window's
   scores are kept.
2. Some minutes without the word (talk, television, radio): every frame's score is
   kept, to count the wakes no one asked for.

Half a second of room sound is scored first: the microphone is open, and a busy one is
told, before phrase 1 is shown.

From the scores, for a range of thresholds, and with one or two frames in a row above
it: the phrases heard, and the false wakes per hour. Only scores are kept: the audio is
scored frame by frame and dropped (AGENTS rule 4). The results line has rates only; the
scores go to a JSON file beside it that is not committed.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

import numpy as np

from jarvis.evals.speakers import RESULTS
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioArray, WakeWordDetector
from jarvis.shared.i18n import t

LIVE_RESULTS = RESULTS.with_name("wake-live.md")
WINDOW_S = 4.0  # to say each phrase, from when it is shown
WARM_UP_S = 0.5  # the microphone is open and the detector hears the room before phrase 1
PAUSE_S = 1.5  # after each window: a late word is not counted for the next phrase
# After a wake, `jarvis talk` listens: the next wake comes later. The detector is never
# reset, so this must stay at least its context (1.975 s): a wake is not counted twice.
REFRACTORY_S = 2.0
SWEEP = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999)
RUNS = (1, 2)  # frames in a row at or above the threshold for a wake


@dataclass(frozen=True)
class Point:
    """What a threshold does, with `run` frames in a row."""

    threshold: float
    run: int
    heard: int  # phrases with a wake in their window
    phrases: int
    false_wakes: int  # wakes in the part without the word
    background_s: float

    @property
    def per_hour(self) -> float | None:
        return self.false_wakes * 3600 / self.background_s if self.background_s else None


@dataclass
class WakeRun:
    model: str
    threshold: float  # the one `jarvis talk` uses: the configuration's, or the model's
    frame_s: float
    windows: list[list[float]] = field(default_factory=list)  # each phrase's frame scores
    background: list[float] = field(default_factory=list)  # the part without the word

    @property
    def background_s(self) -> float:
        return len(self.background) * self.frame_s

    def point(self, threshold: float, run: int) -> Point:
        refractory = round(REFRACTORY_S / self.frame_s)
        return Point(
            threshold=threshold,
            run=run,
            heard=sum(wakes(scores, threshold, run, refractory) > 0 for scores in self.windows),
            phrases=len(self.windows),
            false_wakes=wakes(self.background, threshold, run, refractory),
            background_s=self.background_s,
        )

    def sweep(self) -> list[Point]:
        thresholds = sorted({*SWEEP, self.threshold})
        return [self.point(threshold, run) for run in RUNS for threshold in thresholds]


def peak(scores: Sequence[float], run: int = 1) -> float | None:
    """The best score held for `run` frames in a row; None when there are fewer frames."""
    if len(scores) < run:
        return None
    return max(min(scores[end - run + 1 : end + 1]) for end in range(run - 1, len(scores)))


def wakes(scores: Sequence[float], threshold: float, run: int, refractory: int) -> int:
    """How many times `run` frames in a row reach `threshold`, each wake followed by
    `refractory` frames that cannot wake again (listening has opened)."""
    count = streak = 0
    index = 0
    while index < len(scores):
        streak = streak + 1 if scores[index] >= threshold else 0
        if streak >= run:
            count += 1
            streak = 0
            index += refractory
        index += 1
    return count


class _Scorer:
    """The detector over the microphone's blocks, one score per frame."""

    def __init__(self, detector: WakeWordDetector, blocks: AsyncIterator[AudioArray]) -> None:
        self._detector = detector
        self._blocks = blocks
        self._pending = np.zeros(0, np.float32)

    async def scores(
        self, frames: int, each: Callable[[int, float], None] | None = None
    ) -> list[float]:
        """The next `frames` scores; `each(index, score)` is called as they come."""
        size = self._detector.frame_samples
        found: list[float] = []
        while len(found) < frames:
            while len(self._pending) < size:
                block = await anext(self._blocks)
                self._pending = np.concatenate([self._pending, block.astype(np.float32)])
                del block  # scored below, then dropped (AGENTS rule 4)
            frame, self._pending = self._pending[:size], self._pending[size:]
            value = self._detector.score(frame)
            if each is not None:
                each(len(found), value)
            found.append(value)
        return found


async def run_session(
    detector: WakeWordDetector,
    blocks: AsyncIterator[AudioArray],
    *,
    phrases: Sequence[str],
    turns: int,
    minutes: float,
    threshold: float,
    model: str,
    lang: str,
    out: TextIO,
) -> WakeRun:
    """Say `turns` phrases, then `minutes` without the word; returns the scores.
    `blocks`: the microphone's audio at `CAPTURE_SAMPLE_RATE`, mono. Every line shown
    comes from the locales."""

    def say(key: str, **params: object) -> None:
        print(t(key, lang, **params), file=out, flush=True)

    frame_s = detector.frame_samples / CAPTURE_SAMPLE_RATE
    scorer = _Scorer(detector, blocks)
    result = WakeRun(model=model, threshold=threshold, frame_s=frame_s)
    # Opens the microphone, so that a busy one is told before anything is shown, and
    # phrase 1 has its whole window from when it is shown.
    await scorer.scores(round(WARM_UP_S / frame_s))
    say(
        "wake_session.start",
        count=turns,
        seconds=_minutes(WINDOW_S),
        minutes=_minutes(minutes),
        word=detector.word,
    )
    for index in range(turns):
        say("wake_session.say", number=index + 1, count=turns)
        say("wake_session.phrase", phrase=phrases[index % len(phrases)])
        scores = await scorer.scores(round(WINDOW_S / frame_s))
        best = peak(scores) or 0.0
        key = "wake_session.heard" if best >= threshold else "wake_session.missed"
        say(key, score=_score(best), threshold=_score(threshold))
        result.windows.append(scores)
        await scorer.scores(round(PAUSE_S / frame_s))
    say("wake_session.background", minutes=_minutes(minutes), word=detector.word)
    minute = round(60 / frame_s)
    refractory = round(REFRACTORY_S / frame_s)
    quiet_until = -1

    def each(index: int, value: float) -> None:
        nonlocal quiet_until
        if index and index % minute == 0:
            say("wake_session.left", minutes=_minutes(minutes - index / minute))
        if value >= threshold and index > quiet_until:
            quiet_until = index + refractory
            seconds = round(index * frame_s)
            say(
                "wake_session.false_wake",
                at=f"{seconds // 60}:{seconds % 60:02d}",
                score=_score(value),
            )

    result.background = await scorer.scores(round(minutes * 60 / frame_s), each)
    return result


def _score(value: float | None) -> str:
    """Five decimals: the thresholds that matter are near 1."""
    return f"{value:.5f}" if value is not None and math.isfinite(value) else "n/a"


def _minutes(value: float) -> str:
    return f"{value:g}"


def _pct(count: int, total: int) -> str:
    return f"{count / total:.0%}" if total else "n/a"


def _rate(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "n/a"


def report(run: WakeRun) -> str:
    """The session's results, for the operator."""
    at = run.point(run.threshold, 1)
    lines = [
        f"{at.phrases} phrases, {run.background_s / 60:.1f} min without the word",
        f"at {_score(run.threshold)} (one frame): heard {at.heard} of {at.phrases} "
        f"({_pct(at.heard, at.phrases)}), {at.false_wakes} false "
        f"{'wake' if at.false_wakes == 1 else 'wakes'} "
        f"({_rate(at.per_hour)} per hour)",
    ]
    peaks = sorted(best for scores in run.windows if (best := peak(scores)) is not None)
    if peaks:
        lines.append(
            f"the phrases' best scores: lowest {_score(peaks[0])}, "
            f"median {_score(statistics.median(peaks))}, highest {_score(peaks[-1])}"
        )
    lines.append(
        f"the highest score without the word: {_score(peak(run.background))} (one frame), "
        f"{_score(peak(run.background, 2))} (two frames in a row)"
    )
    lines.append("threshold: heard, false wakes per hour (one frame | two frames in a row)")
    points = run.sweep()
    single = [p for p in points if p.run == 1]
    double = {p.threshold: p for p in points if p.run == 2}
    for one in single:
        two = double[one.threshold]
        mark = "  <- jarvis talk" if one.threshold == run.threshold else ""
        lines.append(
            f"  {_score(one.threshold)}: {_pct(one.heard, one.phrases)}, {_rate(one.per_hour)} "
            f"| {_pct(two.heard, two.phrases)}, {_rate(two.per_hour)}{mark}"
        )
    return "\n".join(lines)


def save(run: WakeRun, path: Path = LIVE_RESULTS) -> Path:
    """One line of rates; the scores in a JSON file beside it that is not committed
    (`evals/results/*.json`)."""
    now = datetime.now(UTC)
    # The scores first: a line in the results always has its scores.
    details = path.with_name(f"wake-live-{now:%Y%m%dT%H%M%S}.json")
    data = asdict(run)
    data["sweep"] = [asdict(p) for p in run.sweep()]
    details.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    if not path.exists():
        path.write_text(
            "# The wake word, live (M1-07)\n\n"
            "`jarvis eval wake --live`: the phrases of `locales/<lang>/wake_session.yaml`, "
            "then some minutes without the word, on the microphone `jarvis talk` uses. "
            "Only scores are kept. *Heard*: phrases with a wake in their window; *false "
            "wakes*: per hour without the word, one frame at or above the threshold. "
            "*Scores*: the JSON file beside this one, not committed.\n\n"
            "| Date (UTC) | Model | Phrases | Minutes without | Threshold | Heard "
            "| False wakes / h | Lowest phrase peak | Highest peak without | Scores |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
            encoding="utf-8",
        )
    at = run.point(run.threshold, 1)
    lowest = min(
        (best for scores in run.windows if (best := peak(scores)) is not None), default=None
    )
    with path.open("a", encoding="utf-8") as file:
        file.write(
            f"| {now:%Y-%m-%dT%H:%M} | {run.model} | {at.phrases} "
            f"| {run.background_s / 60:.1f} | {_score(run.threshold)} "
            f"| {_pct(at.heard, at.phrases)} | {_rate(at.per_hour)} "
            f"| {_score(lowest)} | {_score(peak(run.background))} | {details.name} |\n"
        )
    return path
