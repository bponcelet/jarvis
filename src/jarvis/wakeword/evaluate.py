"""How well the wake word works: detection and false wakes per hour (ticket M1-07).

- Detection: the share of positive windows said by the 10 unseen voices that score
  above the threshold. One window per example: a lower bound of live detection, where
  several windows around the word's end each get a chance.
- False wakes: Common Voice speakers the model never heard, scored every 80 ms as the
  live detector would; a wake is followed by 2 s during which it cannot wake again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from jarvis.backends.speech_embedding import STEP_SAMPLES
from jarvis.wakeword.clips import RATE, WINDOW_EMBEDDINGS

Scores = npt.NDArray[np.float32]
STEP_S = STEP_SAMPLES / RATE
REFRACTORY_S = 2.0
TARGET_FALSE_WAKES_PER_HOUR = 0.5  # the threshold is chosen for this, half the criterion
# Up to 0.9999: the network's sigmoid saturates, so real speech can score above 0.995.
THRESHOLDS = (
    *(float(t) for t in np.round(np.arange(0.05, 1.0, 0.05), 2)),
    *(0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999),
)


def sliding(embeddings: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Every 16-embedding window of a clip, in order, shape (n, 16, 96) (a view)."""
    if len(embeddings) < WINDOW_EMBEDDINGS:
        return np.zeros((0, WINDOW_EMBEDDINGS, embeddings.shape[1]), embeddings.dtype)
    view = np.lib.stride_tricks.sliding_window_view(embeddings, WINDOW_EMBEDDINGS, axis=0)
    return view.transpose(0, 2, 1)


def wakes(scores: Scores, threshold: float) -> int:
    """How many times a stream of scores (one per 80 ms) wakes the assistant."""
    refractory = round(REFRACTORY_S / STEP_S)
    count, ready_at = 0, 0
    for index in np.flatnonzero(scores > threshold).tolist():
        if index >= ready_at:
            count += 1
            ready_at = index + refractory
    return count


def hours(streams: Sequence[Scores]) -> float:
    return sum(len(s) for s in streams) * STEP_S / 3600


@dataclass(frozen=True)
class Result:
    threshold: float
    detected: float  # share of unseen-voice positives
    false_wakes_per_hour: float
    hours: float

    def passes(self) -> bool:
        return self.detected >= 0.9 and self.false_wakes_per_hour < 1.0


def false_wakes_per_hour(streams: Sequence[Scores], threshold: float) -> float:
    total = hours(streams)
    return sum(wakes(s, threshold) for s in streams) / total if total else float("nan")


@dataclass(frozen=True)
class Choice:
    threshold: float
    false_wakes_per_hour: float  # on the validation speakers, at `threshold`
    met: bool  # False: no threshold reached the target; the highest was taken


def choose_threshold(validation: Sequence[Scores]) -> Choice:
    """The lowest threshold with at most the target false wakes on the validation speakers.

    If none reaches it, the highest, with `met` False: say so, never report it as chosen.
    """
    rate = float("nan")
    for threshold in THRESHOLDS:
        rate = false_wakes_per_hour(validation, threshold)
        if rate <= TARGET_FALSE_WAKES_PER_HOUR:
            return Choice(threshold, rate, met=True)
    return Choice(THRESHOLDS[-1], rate, met=False)


def measure(
    score: Callable[[npt.NDArray[np.floating]], Scores],
    unseen_positives: npt.NDArray[np.floating],
    test_clips: Sequence[npt.NDArray[np.floating]],
    threshold: float,
) -> Result:
    positives = score(unseen_positives)
    streams = [score(sliding(clip)) for clip in test_clips]
    return Result(
        threshold=threshold,
        detected=float(np.mean(positives > threshold)) if len(positives) else float("nan"),
        false_wakes_per_hour=false_wakes_per_hour(streams, threshold),
        hours=hours(streams),
    )
