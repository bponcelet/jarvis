"""The wake-word model: a small network over 16 speech embeddings (ticket M1-07).

Input: the last 16 embeddings (1.975 s of audio), normalized with the training set's
mean and spread. Two hidden layers of 64 (ReLU), one output: the probability that the
word was just said. Trained here with Adam, in numpy: no new dependency, no GPU, a few
minutes on a laptop. The file is a few hundred kilobytes (`.npz`).
"""

from __future__ import annotations

import itertools
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from jarvis.backends.speech_embedding import EMBEDDING_SIZE
from jarvis.wakeword.clips import WINDOW_EMBEDDINGS

log = logging.getLogger(__name__)

Floats = npt.NDArray[np.float32]
Windows = npt.NDArray[np.floating]  # (n, 16, 96), float16 or float32
INPUT_SIZE = WINDOW_EMBEDDINGS * EMBEDDING_SIZE
FORMAT = 1


@dataclass
class WakeWordModel:
    word: str
    mean: Floats
    spread: Floats
    layers: list[tuple[Floats, Floats]]
    threshold: float = 0.5

    def score(self, windows: Windows) -> Floats:
        """Probability per window (n, 16, 96) that the word ends in it, shape (n,)."""
        if len(windows) == 0:
            return np.zeros(0, np.float32)
        x = (np.asarray(windows, np.float32).reshape(len(windows), -1) - self.mean) / self.spread
        for weights, bias in self.layers[:-1]:
            x = np.maximum(x @ weights + bias, 0.0)
        weights, bias = self.layers[-1]
        logits = (x @ weights + bias)[:, 0]
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))).astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        about = {"format": FORMAT, "word": self.word, "threshold": self.threshold}
        arrays: dict[str, npt.NDArray[np.generic]] = {
            "about": np.array(json.dumps(about)),
            "mean": self.mean,
            "spread": self.spread,
        }
        for index, (weights, bias) in enumerate(self.layers):
            arrays[f"w{index}"], arrays[f"b{index}"] = weights, bias
        np.savez(path, allow_pickle=False, **arrays)

    @classmethod
    def load(cls, path: Path) -> WakeWordModel:
        with np.load(path) as data:
            about = json.loads(str(data["about"]))
            if about.get("format") != FORMAT:
                raise ValueError(f"{path}: unknown wake-word model format {about.get('format')}")
            count = sum(name.startswith("w") for name in data.files)
            layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(count)]
            return cls(
                about["word"], data["mean"], data["spread"], layers, float(about["threshold"])
            )


@dataclass
class Training:
    hidden: int = 64
    steps: int = 8000
    batch: int = 256
    learning_rate: float = 1e-3
    dropout: float = 0.3
    weight_decay: float = 1e-4
    negative_weight: float = 4.0  # a false wake costs more than a miss


def train(
    word: str,
    positives: Windows,
    negatives: Windows,
    rng: np.random.Generator,
    *,
    more_negatives: Callable[[int], Windows] | None = None,
    settings: Training | None = None,
) -> WakeWordModel:
    """Fit the network; `more_negatives(n)` draws n windows from a large set (Common Voice)."""
    settings = settings or Training()
    sample = np.concatenate([positives[:2000], negatives[:2000]]).astype(np.float32)
    flat = sample.reshape(len(sample), -1)
    mean = flat.mean(axis=0).astype(np.float32)
    spread = (flat.std(axis=0) + 1e-3).astype(np.float32)
    sizes = [INPUT_SIZE, settings.hidden, settings.hidden, 1]
    layers = [
        (
            (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32),
            np.zeros(b, np.float32),
        )
        for a, b in itertools.pairwise(sizes)
    ]
    model = WakeWordModel(word, mean, spread, layers)
    params = [array for layer in layers for array in layer]
    moments = [np.zeros_like(p) for p in params]
    squares = [np.zeros_like(p) for p in params]
    half = settings.batch // 2
    started = time.perf_counter()
    for step in range(1, settings.steps + 1):
        pos = positives[rng.integers(len(positives), size=half)]
        if more_negatives is not None:
            neg = np.concatenate(
                [
                    negatives[rng.integers(len(negatives), size=half // 2)],
                    more_negatives(half - half // 2),
                ]
            )
        else:
            neg = negatives[rng.integers(len(negatives), size=half)]
        x = (
            np.concatenate([pos, neg]).astype(np.float32).reshape(settings.batch, -1) - mean
        ) / spread
        target = np.r_[np.ones(half), np.zeros(settings.batch - half)].astype(np.float32)
        weight = np.where(target > 0, 1.0, settings.negative_weight).astype(np.float32)
        grads = _gradients(layers, x, target, weight, rng, settings.dropout)
        for i, (param, grad) in enumerate(zip(params, grads, strict=True)):
            if param.ndim == 2:
                grad = grad + settings.weight_decay * param
            moments[i] = 0.9 * moments[i] + 0.1 * grad
            squares[i] = 0.999 * squares[i] + 0.001 * grad**2
            corrected = moments[i] / (1 - 0.9**step)
            scale = np.sqrt(squares[i] / (1 - 0.999**step)) + 1e-8
            param -= (settings.learning_rate * corrected / scale).astype(np.float32)
        if step % 1000 == 0:
            log.info("step %d/%d, %.0f s", step, settings.steps, time.perf_counter() - started)
    return model


def _gradients(
    layers: list[tuple[Floats, Floats]],
    x: Floats,
    target: Floats,
    weight: Floats,
    rng: np.random.Generator,
    dropout: float,
) -> list[Floats]:
    """Gradients of the weighted cross-entropy, in the order of the layers' arrays."""
    inputs = [x]
    masks = []
    for weights, bias in layers[:-1]:
        hidden = np.maximum(inputs[-1] @ weights + bias, 0.0)
        mask = (rng.random(hidden.shape) >= dropout).astype(np.float32) / (1 - dropout)
        masks.append(mask)
        inputs.append(hidden * mask)
    weights, bias = layers[-1]
    logits = (inputs[-1] @ weights + bias)[:, 0]
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    delta = ((probability - target) * weight / weight.sum())[:, None].astype(np.float32)
    grads: list[Floats] = []
    for index in range(len(layers) - 1, -1, -1):
        weights, _ = layers[index]
        grads[:0] = [inputs[index].T @ delta, delta.sum(axis=0)]
        if index:
            delta = (delta @ weights.T) * (inputs[index] > 0) * masks[index - 1]
    return grads
