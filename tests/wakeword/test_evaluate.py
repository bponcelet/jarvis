"""Measuring the wake word (ticket M1-07): wakes, thresholds, Common Voice windows."""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.wakeword import evaluate
from jarvis.wakeword.common_voice import Negatives


def test_a_wake_cannot_repeat_for_2_seconds() -> None:
    scores = np.zeros(100, np.float32)
    scores[[10, 11, 20, 34, 35, 60]] = 0.9  # 2 s = 25 steps of 80 ms
    assert evaluate.wakes(scores, 0.5) == 3  # 10, 35, 60
    assert evaluate.wakes(scores, 0.95) == 0


def test_false_wakes_are_counted_per_hour_of_audio() -> None:
    hour = round(3600 / evaluate.STEP_S)
    stream = np.zeros(hour, np.float32)
    stream[[100, 5_000, 30_000]] = 0.7
    assert evaluate.false_wakes_per_hour([stream[: hour // 2], stream[hour // 2 :]], 0.5) == 3
    assert evaluate.false_wakes_per_hour([stream], 0.8) == 0


def test_the_threshold_is_the_lowest_that_meets_the_target() -> None:
    hour = round(3600 / evaluate.STEP_S)
    stream = np.zeros(hour, np.float32)
    stream[100] = 0.62
    assert evaluate.choose_threshold([stream]) == 0.65
    assert evaluate.choose_threshold([np.full(hour, 0.999, np.float32)]) == 0.995


def test_sliding_gives_every_window_of_a_clip() -> None:
    clip = np.arange(20 * 96, dtype=np.float32).reshape(20, 96)
    windows = evaluate.sliding(clip)
    assert windows.shape == (5, 16, 96)
    np.testing.assert_array_equal(windows[2], clip[2:18])
    assert evaluate.sliding(clip[:10]).shape == (0, 16, 96)


def test_measure_reports_both_criteria() -> None:
    hour = round(3600 / evaluate.STEP_S)

    def score(windows: np.ndarray) -> np.ndarray:
        return windows[:, -1, 0].astype(np.float32)

    positives = np.zeros((10, 16, 96), np.float32)
    positives[:9, -1, 0] = 0.9
    quiet = np.zeros((hour + 15, 96), np.float32)
    result = evaluate.measure(score, positives, [quiet], threshold=0.5)
    assert result.detected == pytest.approx(0.9)
    assert result.false_wakes_per_hour == 0 and result.hours == pytest.approx(1.0, abs=1e-3)
    assert result.passes()


def test_the_sampler_draws_windows_inside_one_clip_of_the_chosen_folds() -> None:
    lengths, folds = [30, 10, 20, 40], [0, 0, 1, 2]
    embeddings = np.concatenate(
        [np.full((n, 96), clip, np.float16) for clip, n in enumerate(lengths)]
    )
    starts = np.cumsum([0, *lengths[:-1]])
    negatives = Negatives(
        embeddings, starts, np.array(folds, np.int8), np.zeros(len(folds), np.bool_)
    )
    draw = negatives.sampler({0, 1}, np.random.default_rng(0))
    windows = draw(500)
    assert windows.shape == (500, 16, 96)
    clip_ids = windows[:, :, 0]
    assert (clip_ids == clip_ids[:, :1]).all()  # never across two clips
    assert set(np.unique(clip_ids).tolist()) == {0.0, 2.0}  # clip 1 is too short, 3 is fold 2
