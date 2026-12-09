"""The wake-word network (ticket M1-07): gradients, training, file. Generated data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jarvis.wakeword import model as wake_model
from jarvis.wakeword.model import Training, WakeWordModel, train


def classes(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Two kinds of windows that differ in a few embedding values, as the word would."""
    positives = rng.standard_normal((count, 16, 96)).astype(np.float32)
    negatives = rng.standard_normal((count, 16, 96)).astype(np.float32)
    positives[:, 10:14, :8] += 1.5
    return positives, negatives


def test_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(0)
    layers = [
        (rng.standard_normal((5, 4)).astype(np.float32), rng.standard_normal(4).astype(np.float32)),
        (rng.standard_normal((4, 3)).astype(np.float32), rng.standard_normal(3).astype(np.float32)),
        (rng.standard_normal((3, 1)).astype(np.float32), rng.standard_normal(1).astype(np.float32)),
    ]
    x = rng.standard_normal((6, 5)).astype(np.float32)
    target = np.array([1, 0, 1, 0, 0, 1], np.float32)
    weight = np.array([1, 4, 1, 4, 4, 1], np.float32)

    def loss() -> float:
        h = x.astype(np.float64)
        for w, b in layers[:-1]:
            h = np.maximum(h @ w + b, 0)
        p = 1 / (1 + np.exp(-(h @ layers[-1][0] + layers[-1][1])[:, 0]))
        terms = -(target * np.log(p) + (1 - target) * np.log(1 - p))
        return float((terms * weight).sum() / weight.sum())

    grads = wake_model._gradients(layers, x, target, weight, rng, dropout=0.0)
    params = [a for layer in layers for a in layer]
    for param, grad in zip(params, grads, strict=True):
        assert grad.shape == param.shape
        flat, step = param.reshape(-1), 1e-3
        for i in range(min(flat.size, 6)):
            flat[i] += step
            up = loss()
            flat[i] -= 2 * step
            down = loss()
            flat[i] += step
            assert grad.reshape(-1)[i] == pytest.approx((up - down) / (2 * step), abs=2e-3)


def test_training_separates_the_word_from_the_rest() -> None:
    rng = np.random.default_rng(1)
    positives, negatives = classes(rng, 600)
    model = train("Jarvis", positives[:500], negatives[:500], rng, settings=Training(steps=600))
    assert np.mean(model.score(positives[500:]) > 0.5) > 0.95
    assert np.mean(model.score(negatives[500:]) > 0.5) < 0.05


def test_more_negatives_are_drawn_during_training() -> None:
    rng = np.random.default_rng(2)
    positives, negatives = classes(rng, 200)
    drawn: list[int] = []

    def more(count: int) -> np.ndarray:
        drawn.append(count)
        return rng.standard_normal((count, 16, 96)).astype(np.float16)

    train("Jarvis", positives, negatives, rng, more_negatives=more, settings=Training(steps=5))
    assert drawn == [64] * 5  # half of each batch's 128 negatives


def test_the_model_round_trips_through_a_file(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    positives, negatives = classes(rng, 100)
    model = train("Jarvis", positives, negatives, rng, settings=Training(steps=20))
    model.threshold = 0.85
    model.save(tmp_path / "wake.npz")
    loaded = WakeWordModel.load(tmp_path / "wake.npz")
    assert loaded.word == "Jarvis" and loaded.threshold == 0.85
    np.testing.assert_allclose(loaded.score(positives), model.score(positives), rtol=1e-6)
    assert model.score(np.zeros((0, 16, 96))).shape == (0,)
