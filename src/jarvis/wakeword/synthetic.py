"""Synthesized examples for the wake word, said by Kokoro's voices (ticket M1-07).

Every Kokoro voice (54, of every language Kokoro speaks) says the word with French and
English phonemes, at several speeds; blends of two voices make more speakers. Ten
voices are kept apart: the acceptance test ("unseen voices") is measured on them only.
The same speakers say near-miss words and ordinary sentences: the negatives the model
must refuse. Audio stays in memory; only the embeddings are kept (ADR 0012).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, Field

from jarvis.shared.engines import AudioChunk
from jarvis.shared.resample import resample
from jarvis.wakeword import clips

log = logging.getLogger(__name__)

Floats = npt.NDArray[np.float32]

KOKORO_RATE = 24_000
VOICES = (
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole",
    "af_nova", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir",
    "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa", "bf_alice", "bf_emma",
    "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis", "ef_dora",
    "em_alex", "em_santa", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara",
    "im_nicola", "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo", "pf_dora",
    "pm_alex", "pm_santa", "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian",
    "zm_yunxi", "zm_yunxia", "zm_yunyang",
)  # fmt: skip
# Never trained on: the "unseen voices" of the acceptance criterion, five women and five
# men of several accents. Some Kokoro voices are one speaker in two languages (em_alex
# and pm_alex, ef_dora and pf_dora: style vectors correlated at 0.97, against 0.41 for
# a typical pair); none of these is here, and no test voice correlates above 0.85 with
# a training voice (tests/wakeword/test_voices_model.py).
TEST_VOICES = (
    "af_nova", "am_michael", "am_onyx", "bf_isabella", "bm_george", "hf_beta", "if_sara",
    "im_nicola", "jm_kumo", "zf_xiaoni",
)  # fmt: skip
TRAIN_VOICES = tuple(voice for voice in VOICES if voice not in TEST_VOICES)
SPEEDS = (0.8, 1.25)
FOLLOW_UP_PROBABILITY = 0.4


class Phrases(BaseModel):
    """A language's training phrases (`fr.yaml`)."""

    wake_word: list[str] = Field(min_length=1)
    prefixes: list[str] = Field(default_factory=lambda: [""])
    follow_ups: list[str] = Field(default_factory=list)
    confusables: list[str] = Field(default_factory=list)
    sentences: list[str] = Field(default_factory=list)


def load_phrases(lang: str = "fr") -> Phrases:
    path = Path(__file__).with_name(f"{lang}.yaml")
    return Phrases.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class Renderer(Protocol):
    """The part of `KokoroSynthesizer` used here."""

    def style_table(self, voice: str) -> Floats: ...

    def phonemes(self, text: str, lang: str) -> str: ...

    def render(self, phonemes: str, style_table: Floats, *, speed: float = 1.0) -> Floats: ...


@dataclass(frozen=True)
class Speaker:
    """A voice, or a blend of two: `weight` of the first, the rest of the second."""

    name: str
    voices: tuple[str, ...]
    weight: float = 1.0
    test: bool = False


def speakers(rng: np.random.Generator, blends: int) -> list[Speaker]:
    """Every training voice, `blends` blends of two of them, then the test voices."""
    chosen = [Speaker(voice, (voice,)) for voice in TRAIN_VOICES]
    for _ in range(blends):
        first, second = rng.choice(len(TRAIN_VOICES), size=2, replace=False)
        pair = (TRAIN_VOICES[first], TRAIN_VOICES[second])
        weight = round(float(rng.uniform(0.25, 0.75)), 2)
        chosen.append(Speaker(f"{pair[0]}+{pair[1]}@{weight}", pair, weight))
    return chosen + [Speaker(voice, (voice,), test=True) for voice in TEST_VOICES]


@dataclass
class Examples:
    """Embedding windows (n, 16, 96) with, for each, the speaker that said it."""

    windows: npt.NDArray[np.float16]
    speakers: npt.NDArray[np.str_]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, windows=self.windows, speakers=self.speakers)

    @classmethod
    def load(cls, path: Path) -> Examples:
        with np.load(path) as data:
            return cls(data["windows"], data["speakers"])


class Synthesis:
    """Renders phrases with one speaker at 16 kHz."""

    def __init__(self, renderer: Renderer, lang: str = "fr") -> None:
        self._renderer = renderer
        self._lang = lang
        self._phonemes: dict[str, str] = {}

    def style(self, speaker: Speaker) -> Floats:
        tables = [self._renderer.style_table(voice) for voice in speaker.voices]
        if len(tables) == 1:
            return tables[0]
        return (speaker.weight * tables[0] + (1 - speaker.weight) * tables[1]).astype(np.float32)

    def say(self, phonemes: str, style: Floats, speed: float) -> Floats:
        audio = self._renderer.render(phonemes, style, speed=speed)
        if not len(audio):  # a noise-only window labelled positive would teach nonsense
            raise ValueError(f"Kokoro said nothing for {phonemes!r}: unknown phonemes?")
        return resample(AudioChunk(audio, KOKORO_RATE), clips.RATE).samples

    def text(self, text: str) -> str:
        if text not in self._phonemes:
            self._phonemes[text] = self._renderer.phonemes(text, self._lang)
        return self._phonemes[text]


def examples(
    renderer: Renderer,
    embed: Callable[[Floats], Floats],
    phrases: Phrases,
    rng: np.random.Generator,
    *,
    blends: int = 60,
    augmentations: int = 2,
    noise_windows: int = 500,
) -> tuple[Examples, Examples]:
    """Positive and negative windows from every speaker. Takes about 20 minutes."""
    synthesis = Synthesis(renderer)
    positives: list[tuple[Floats, str]] = []
    negatives: list[tuple[Floats, str]] = []
    everyone = speakers(rng, blends)
    started = time.perf_counter()
    others: list[Floats] = []  # the previous speaker's speech: babble from someone else
    for index, speaker in enumerate(everyone, 1):
        style = synthesis.style(speaker)
        follow_ups = [synthesis.say(synthesis.text(t), style, 1.0) for t in phrases.follow_ups]
        babble = others  # none for the very first speaker
        for window in _positive_windows(
            synthesis, style, phrases, rng, augmentations, follow_ups, babble
        ):
            positives.append((embed(window), speaker.name))
        for window in _negative_windows(synthesis, style, phrases, rng, follow_ups, babble):
            negatives.append((embed(window), speaker.name))
        others = follow_ups
        if index % 10 == 0 or index == len(everyone):
            log.info(
                "%d/%d speakers, %d positive and %d negative windows, %.0f s",
                index,
                len(everyone),
                len(positives),
                len(negatives),
                time.perf_counter() - started,
            )
    for _ in range(noise_windows):
        negatives.append((embed(clips.noise_window(rng)), "noise"))
    return _pack(positives), _pack(negatives)


def _follow_up(follow_ups: Sequence[Floats], rng: np.random.Generator) -> Floats | None:
    """Speech after the word 40% of the time ("Jarvis, quelle heure..."), else none."""
    if follow_ups and rng.random() < FOLLOW_UP_PROBABILITY:
        return follow_ups[int(rng.integers(len(follow_ups)))]
    return None


def _positive_windows(
    synthesis: Synthesis,
    style: Floats,
    phrases: Phrases,
    rng: np.random.Generator,
    augmentations: int,
    follow_ups: Sequence[Floats],
    babble: Sequence[Floats],
) -> Iterator[Floats]:
    for word in phrases.wake_word:
        for speed in (rng.uniform(*SPEEDS) for _ in range(3)):
            prefix = phrases.prefixes[int(rng.integers(len(phrases.prefixes)))]
            audio = synthesis.say(prefix + word, style, float(speed))
            for _ in range(augmentations):
                end_s = float(rng.uniform(*clips.WORD_END_S))
                after = _follow_up(follow_ups, rng)
                yield clips.augment(audio, rng, end_s=end_s, babble=babble, after=after)


def _negative_windows(
    synthesis: Synthesis,
    style: Floats,
    phrases: Phrases,
    rng: np.random.Generator,
    follow_ups: Sequence[Floats],
    babble: Sequence[Floats],
) -> Iterator[Floats]:
    """Near-miss words ending where the word would, and ordinary sentences anywhere.

    Made exactly like the positives (babble, the rest of a request after the word), so
    that only the word tells them apart.
    """
    for text in phrases.confusables:
        prefix = phrases.prefixes[int(rng.integers(len(phrases.prefixes)))]  # "Hé Gervais"
        audio = synthesis.say(prefix + synthesis.text(text), style, float(rng.uniform(*SPEEDS)))
        end_s = float(rng.uniform(*clips.WORD_END_S))
        after = _follow_up(follow_ups, rng)
        yield clips.augment(audio, rng, end_s=end_s, babble=babble, after=after)
    count = min(6, len(phrases.sentences))
    chosen = rng.choice(len(phrases.sentences), size=count, replace=False)
    for i in chosen:
        text = phrases.sentences[int(i)]
        audio = synthesis.say(synthesis.text(text), style, float(rng.uniform(*SPEEDS)))
        length_s = len(audio) / clips.RATE
        for _ in range(2):
            end_s = float(rng.uniform(-length_s + 0.5, 0.5))  # any part of the sentence
            yield clips.augment(audio, rng, end_s=end_s, babble=babble)


def _pack(items: Sequence[tuple[Floats, str]]) -> Examples:
    if not items:
        return Examples(
            np.zeros((0, clips.WINDOW_EMBEDDINGS, 96), np.float16), np.array([], np.str_)
        )
    windows = np.stack([window for window, _ in items]).astype(np.float16)
    return Examples(windows, np.array([name for _, name in items]))
