"""Synthesized wake-word examples (ticket M1-07), with a stand-in for Kokoro."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jarvis.wakeword import clips, synthetic
from jarvis.wakeword.synthetic import Examples, Phrases


class FakeKokoro:
    """A tone per phoneme string, louder for the wake word; records what it said."""

    def __init__(self) -> None:
        self.said: list[tuple[str, float, float]] = []

    def style_table(self, voice: str) -> np.ndarray:
        return np.full((4, 256), float(synthetic.VOICES.index(voice)), np.float32)

    def phonemes(self, text: str, lang: str) -> str:
        return f"<{text}>"

    def render(self, phonemes: str, style_table: np.ndarray, *, speed: float = 1.0) -> np.ndarray:
        self.said.append((phonemes, float(style_table[0, 0]), speed))
        t = np.arange(int(0.4 * 24_000 / speed)) / 24_000
        return (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def fake_embed(window: np.ndarray) -> np.ndarray:
    assert window.shape == (clips.WINDOW_SAMPLES,)
    return np.full((16, 96), clips.rms(window), np.float32)


PHRASES = Phrases(
    wake_word=["ʒaʁvˈis", "ʤˈɑːɹvɪs"],
    prefixes=["", "ˈe "],
    follow_ups=["Quelle heure est-il ?"],
    confusables=["Gervais", "jardin"],
    sentences=["Il fait froid ce matin.", "On mange des pâtes."],
)


def test_the_test_voices_are_never_trained_on() -> None:
    assert len(synthetic.VOICES) == 54 and len(synthetic.TEST_VOICES) == 10
    assert set(synthetic.TEST_VOICES) <= set(synthetic.VOICES)
    rng = np.random.default_rng(0)
    speakers = synthetic.speakers(rng, blends=30)
    trained = {v for s in speakers if not s.test for v in s.voices}
    tested = {v for s in speakers if s.test for v in s.voices}
    assert trained.isdisjoint(tested) and tested == set(synthetic.TEST_VOICES)
    assert sum("+" in s.name for s in speakers) == 30


def test_examples_cover_every_speaker_and_phrase() -> None:
    kokoro = FakeKokoro()
    rng = np.random.default_rng(0)
    positives, negatives = synthetic.examples(
        kokoro, fake_embed, PHRASES, rng, blends=2, augmentations=2, noise_windows=5
    )
    speakers = 54 + 2
    assert positives.windows.shape == (speakers * 2 * 3 * 2, 16, 96)
    assert positives.windows.dtype == np.float16
    assert set(positives.speakers) >= set(synthetic.VOICES)
    per_speaker = len(PHRASES.confusables) + 2 * len(PHRASES.sentences)
    assert len(negatives.windows) == speakers * per_speaker + 5
    said = {phonemes for phonemes, _, _ in kokoro.said}
    assert {"ʒaʁvˈis", "ʤˈɑːɹvɪs", "<Gervais>", "<On mange des pâtes.>"} <= {
        p.removeprefix("ˈe ") for p in said
    }
    assert all(0.8 <= speed <= 1.25 or speed == 1.0 for _, _, speed in kokoro.said)
    prefixed = {p for p, _, _ in kokoro.said if p.startswith("ˈe <")}
    assert prefixed & {"ˈe <Gervais>", "ˈe <jardin>"}  # near misses get "Hé" too


def test_a_blend_mixes_two_voices() -> None:
    synthesis = synthetic.Synthesis(FakeKokoro())
    blend = synthetic.Speaker("x", ("af_heart", "ff_siwis"), weight=0.25)
    expected = 0.25 * synthetic.VOICES.index("af_heart") + 0.75 * synthetic.VOICES.index("ff_siwis")
    assert synthesis.style(blend)[0, 0] == np.float32(expected)


def test_examples_round_trip_through_a_file(tmp_path: Path) -> None:
    examples = Examples(np.ones((3, 16, 96), np.float16), np.array(["a", "b", "c"]))
    examples.save(tmp_path / "x.npz")
    loaded = Examples.load(tmp_path / "x.npz")
    np.testing.assert_array_equal(loaded.windows, examples.windows)
    assert loaded.speakers.tolist() == ["a", "b", "c"]


def test_the_french_phrases_load() -> None:
    phrases = synthetic.load_phrases("fr")
    assert "ʒaʁvˈis" in phrases.wake_word
    assert len(phrases.confusables) >= 10 and len(phrases.sentences) >= 10
    assert not any("jarvis" in text.lower() for text in phrases.confusables + phrases.sentences)


def test_silence_from_kokoro_is_never_a_positive() -> None:
    class Mute(FakeKokoro):
        def render(
            self, phonemes: str, style_table: np.ndarray, *, speed: float = 1.0
        ) -> np.ndarray:
            return np.zeros(0, np.float32)

    synthesis = synthetic.Synthesis(Mute())
    with pytest.raises(ValueError, match="said nothing"):
        synthesis.say("ʒaʁvˈis", np.zeros((4, 256), np.float32), 1.0)
