"""`jarvis eval speakers` without Kokoro or the model (ticket M3-02): fake voices are
tones, which the fake encoder tells apart by pitch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jarvis.backends.fake import FakeSpeakerEncoder
from jarvis.evals import speakers
from jarvis.shared.engines import AudioChunk

PITCHES = {"voice_a": 150, "voice_b": 400, "voice_c": 1000}


def render(voice: str, sentence: str) -> np.ndarray:
    seconds = 1.0 + 0.1 * len(sentence) % 1.0  # each sentence its own length
    t = np.arange(int(16_000 * seconds)) / 16_000
    return (0.3 * np.sin(2 * np.pi * PITCHES[voice] * t + len(sentence))).astype(np.float32)


async def embed(samples: np.ndarray) -> np.ndarray:
    return await FakeSpeakerEncoder().embed(AudioChunk(samples, 16_000))


async def test_distinct_voices_are_all_identified_with_no_error() -> None:
    run = await speakers.run_speakers(
        render,
        embed,
        ["Une phrase.", "Une autre, plus longue."],
        voices=list(PITCHES),
        threshold=0.75,
        model="fake",
    )
    assert run.clean.identification == 1.0 and run.clean.eer == 0.0
    assert run.noisy.identification == 1.0  # a tone 10 dB over white noise keeps its pitch
    assert run.clean.false_rejects == 0.0 and run.clean.false_accepts == 0.0
    assert run.worst == []
    assert "3 voices x 2 sentences" in speakers.report(run)


async def test_two_names_for_one_voice_are_confused() -> None:
    PITCHES["voice_twin"] = 150  # the same pitch as voice_a: one speaker, two names
    try:
        run = await speakers.run_speakers(
            render,
            embed,
            ["Une phrase.", "Une autre."],
            voices=["voice_a", "voice_twin", "voice_b"],
            threshold=0.75,
            model="fake",
        )
    finally:
        del PITCHES["voice_twin"]
    assert run.clean.identification < 1.0 and run.clean.false_accepts > 0
    assert {voice for voice, _ in run.worst} <= {"voice_a", "voice_twin"}


def test_the_equal_error_rate_is_where_both_errors_meet() -> None:
    assert speakers.equal_error_rate([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]) == (0.0, 0.7)
    eer, threshold = speakers.equal_error_rate([0.9, 0.5, 0.8, 0.7], [0.1, 0.6, 0.2, 0.3])
    assert eer == pytest.approx(0.25) and 0.5 < threshold <= 0.6


def test_noise_is_at_the_stated_level() -> None:
    rng = np.random.default_rng(1)
    speech = np.sin(np.arange(160_000) / 10).astype(np.float32)
    noise = speakers.add_noise(speech, rng) - speech
    ratio = 10 * np.log10(np.mean(speech**2) / np.mean(noise**2))
    assert ratio == pytest.approx(10.0, abs=0.1)


def test_the_suite_keeps_one_name_per_kokoro_speaker() -> None:
    assert not set(speakers.SAME_SPEAKER) & set(speakers.VOICES)
    assert len(speakers.VOICES) == 50
    assert len(speakers.load_sentences()) == 5


async def test_a_run_is_saved_as_a_line_and_its_details(tmp_path: Path) -> None:
    run = await speakers.run_speakers(
        render, embed, ["Une phrase."] * 2, voices=list(PITCHES), threshold=0.75, model="fake"
    )
    path = speakers.save(run, tmp_path / "speakers.md")
    lines = path.read_text("utf-8").splitlines()
    assert lines[-1].startswith("| 20") and "| fake | 3 | 2 | 100.0% |" in lines[-1]
    assert len(list(tmp_path.glob("speakers-*.json"))) == 1
    rows = (tmp_path / "speaker-identification.md").read_text("utf-8").splitlines()
    assert [row.split(" | ")[5] for row in rows[-2:]] == ["clean", "noisy"]


def test_a_sample_is_never_matched_with_its_own_utterance() -> None:
    # Two voices, one sentence each: without its own utterance, a sample's only other
    # sample is the other voice's.
    probes = np.eye(2, dtype=np.float32)
    condition, _ = speakers.measure(
        "noisy", probes, ["a", "b"], probes, ["a", "b"], 0.75, same_set=True
    )
    assert condition.identified == 0


def test_profiles_are_identified_as_a_turn_is() -> None:
    # Two voices of three samples each, one apart from the other; a third voice close
    # to the first.
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(16), rng.standard_normal(16)
    near_a = a + 0.05 * rng.standard_normal(16)

    def samples(base: np.ndarray) -> list[np.ndarray]:
        rows = [base + 0.02 * rng.standard_normal(16) for _ in range(3)]
        return [row / np.linalg.norm(row) for row in rows]

    vectors = np.stack(samples(a) + samples(b) + samples(near_a)).astype(np.float32)
    names = ["a"] * 3 + ["b"] * 3 + ["near_a"] * 3
    found = speakers.identify_profiles(
        "clean", vectors, vectors, names, threshold=0.5, margin=0.1, same_set=True
    )
    assert found.probes == 9
    assert found.recognised == 3  # b's samples: alone, ahead
    assert found.close == 6  # a and near_a: within the margin of each other
    assert found.wrong == 0 and found.missed == 0
    assert found.strangers_accepted == 6  # a taken for near_a, and the reverse
    assert found.suggested > 0.9  # only b's strangers are under it


def test_households_count_members_recognised_and_strangers_taken() -> None:
    # Three voices; each sample scores 0.9 against its own voice, 0.7 against the next.
    profiles = np.array([[0.9, 0.7, 0.0], [0.0, 0.9, 0.7], [0.7, 0.0, 0.9]])
    own = np.array([0, 1, 2])
    (low, high) = speakers.households(profiles, own, 0.1, (0.6, 0.8), size=2, count=50)
    assert low.recognised == 1.0 and high.recognised == 1.0
    # Two of three voices: a stranger always meets the voice it scores 0.7 against.
    assert low.strangers == 1.0 and high.strangers == 0.0


def test_no_profile_meets_a_sample_of_the_probe_s_own_sentence() -> None:
    # Two voices say two sentences; sentence 0 is an exact match across voices.
    same_words = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vectors = np.stack([same_words, [0.0, 1.0, 0.0], same_words, [0.0, 0.0, 1.0]]).astype(
        np.float32
    )
    profiles, order = speakers.profile_scores(
        vectors, vectors, ["a", "a", "b", "b"], same_set=True, sentences=[0, 1, 0, 1]
    )
    assert order == ["a", "b"]
    # Probe 0 (a, sentence 0) meets only sentence 1 of each voice: never b's same words.
    assert profiles[0].tolist() == [0.0, 0.0]
