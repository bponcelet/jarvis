"""Voice enrolment with generated voices (ticket M3-03): a fake voice is a tone, which
the fake encoder turns into one fixed vector per pitch. No microphone, no recording."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator, Sequence

import numpy as np
import pytest

from jarvis.backends.fake import FakeSpeakerEncoder, FakeVoiceActivityDetector
from jarvis.services.household.enrolment import (
    MAX_VOICE_REFUSALS,
    Enrolment,
    EnrolmentStopped,
    Measured,
    Problem,
    load_sentences,
    measure,
    run_enrolment,
    score,
)
from jarvis.services.household.store import Household, NewVoiceprint
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import AudioChunk
from jarvis.shared.i18n import t

RATE = 16_000
SETTINGS = SpeakerIdSettings(backend="fake")
GOOD = Measured(2.5, 2.0, -15.0, 30.0)


def voice(pitch: float, seconds: float = 2.5, amplitude: float = 0.3) -> AudioChunk:
    """A generated "voice": a tone, in a quiet room (silence before and after)."""
    time = np.arange(int(RATE * seconds)) / RATE
    tone = amplitude * np.sin(2 * np.pi * pitch * time)
    room = np.zeros(RATE // 4)
    return AudioChunk(np.concatenate([room, tone, room]).astype(np.float32), RATE)


def vector(pitch: int) -> np.ndarray:
    from jarvis.backends.fake import voice_vector

    return voice_vector(pitch)


async def read(chunks: Sequence[AudioChunk]) -> AsyncIterator[AudioChunk]:
    for chunk in chunks:
        yield chunk


def household() -> Household:
    opened, _ = Household.open("sqlite:///:memory:")
    return opened


async def enrol(
    home: Household,
    name: str,
    chunks: Sequence[AudioChunk],
    *,
    reset: bool = False,
    vad: FakeVoiceActivityDetector | None = None,
    out: io.StringIO | None = None,
) -> tuple[int, str]:
    profile = home.find(name)
    assert profile is not None
    out = out if out is not None else io.StringIO()
    count = await run_enrolment(
        home,
        profile,
        settings=SETTINGS,
        encoder=FakeSpeakerEncoder(),
        vad=vad or FakeVoiceActivityDetector(),
        vad_threshold=0.5,
        recordings=read(chunks),
        sentences=load_sentences("fr"),
        how="(how)",
        out=out,
        reset=reset,
    )
    return count, out.getvalue()


def test_a_sample_is_measured_for_speech_level_and_room_noise() -> None:
    measured = measure(voice(200).samples, FakeVoiceActivityDetector(), 0.5)
    assert measured.duration_s == pytest.approx(3.0)
    assert measured.speech_s == pytest.approx(2.5, abs=0.05)
    assert measured.level_dbfs == pytest.approx(-13.5, abs=0.5)  # a 0.3 sine
    assert measured.quality == 60.0  # silence around it: as clean as can be


def test_silence_has_no_speech() -> None:
    measured = measure(np.zeros(RATE, np.float32), FakeVoiceActivityDetector(), 0.5)
    assert measured.speech_s == 0.0 and measured.level_dbfs == -np.inf


async def test_five_sentences_store_five_voiceprints() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    count, printed = await enrol(home, "Camille", [voice(200)] * 5)
    assert count == 5 and len(home.voiceprints()) == 5
    assert {p.model for p in home.voiceprints()} == {"fake-pitch-1"}
    assert t("enrol.done", "fr", name="Camille", count=5) in printed
    sentences = load_sentences("fr")
    assert all(s in printed for s in sentences[:5]) and sentences[5] not in printed


@pytest.mark.parametrize(
    ("bad", "problem", "vad"),
    [
        (voice(200, seconds=1.0), Problem.TOO_SHORT, None),
        (voice(200, amplitude=0.004), Problem.TOO_QUIET, FakeVoiceActivityDetector(level=0.001)),
        (AudioChunk(np.zeros(RATE * 2, np.float32), RATE), Problem.TOO_SHORT, None),
    ],
)
async def test_a_poor_sample_is_explained_and_read_again(
    bad: AudioChunk, problem: Problem, vad: FakeVoiceActivityDetector | None
) -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    count, printed = await enrol(home, "Camille", [voice(200), bad, *[voice(200)] * 4], vad=vad)
    assert count == 5
    assert printed.count(t(f"enrol.{problem}", "fr")) == 1
    first, second = load_sentences("fr")[:2]
    assert printed.count(second) == 2  # the same sentence, read again
    assert printed.count(first) == 1


async def test_someone_else_reading_is_refused_from_the_third_sample() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    chunks = [voice(200), voice(200), voice(450), *[voice(200)] * 3]
    count, printed = await enrol(home, "Camille", chunks)
    assert count == 5
    assert printed.count(t("enrol.not_the_same_voice", "fr")) == 1


async def test_the_first_two_must_agree_or_everything_starts_again() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    chunks = [voice(450), voice(200), *[voice(200)] * 5]
    count, printed = await enrol(home, "Camille", chunks)
    assert count == 5
    assert printed.count(t("enrol.first_two_differ", "fr")) == 1
    first, second = load_sentences("fr")[:2]
    assert printed.count(first) == 2 and printed.count(second) == 2  # from the start again
    stored = {p.vector.tobytes() for p in home.voiceprints()}
    assert stored == {vector(200).tobytes()}  # the other voice was dropped too


async def test_enrolling_again_compares_with_the_stored_samples() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    await enrol(home, "Camille", [voice(200)] * 5)
    count, printed = await enrol(home, "Camille", [voice(450), *[voice(200)] * 5])
    assert count == 10 and printed.count(t("enrol.not_the_same_voice", "fr")) == 1
    count, _ = await enrol(home, "Camille", [voice(200)] * 5)
    assert count == 10  # the oldest beyond 10 are dropped


async def test_reset_replaces_the_voice() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    await enrol(home, "Camille", [voice(200)] * 5)
    count, _ = await enrol(home, "Camille", [voice(450)] * 5, reset=True)
    assert count == 5
    assert {p.vector.tobytes() for p in home.voiceprints()} == {vector(450).tobytes()}


async def test_a_voice_too_close_to_another_member_is_reported() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    home.add("Beta", "teen", "fr")
    home.add("Gamma", "child", "fr")
    await enrol(home, "Camille", [voice(200)] * 5)
    await enrol(home, "Gamma", [voice(700)] * 5)
    _, printed = await enrol(home, "Beta", [voice(200)] * 5)  # the same "voice"
    assert t("enrol.too_close", "fr", name="Beta", other="Camille") in printed
    assert "Gamma" not in printed


async def test_samples_of_another_model_are_replaced() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    old = [NewVoiceprint(vector(450), 2.0, 30.0)] * 5
    home.enrol(camille.id, old, model="older-model", keep=10)
    count, printed = await enrol(home, "Camille", [voice(200)] * 5)
    assert t("enrol.model_changed", "fr") in printed
    assert count == 5 and {p.model for p in home.voiceprints()} == {"fake-pitch-1"}


async def test_an_interrupted_enrolment_stores_nothing() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    with pytest.raises(StopAsyncIteration):
        await enrol(home, "Camille", [voice(200)] * 3)
    assert home.voiceprints() == []


def test_a_score_is_the_mean_of_the_three_best_similarities() -> None:
    basis = np.eye(4, dtype=np.float32)
    probe = np.array([0.8, 0.6, 0.0, 0.0], np.float32)
    assert score(probe, list(basis)) == pytest.approx((0.8 + 0.6 + 0.0) / 3)
    assert score(probe, []) == -1.0


def test_every_problem_has_a_message() -> None:
    for problem in Problem:
        assert t(f"enrol.{problem}", "fr") != f"enrol.{problem}"
    enrolment = Enrolment(SETTINGS)
    assert enrolment.offer(vector(200), GOOD) is None


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_every_language_has_enough_distinct_sentences(lang: str) -> None:
    sentences = load_sentences(lang)
    assert len(set(sentences)) == len(sentences) >= SETTINGS.enrol_samples


async def test_a_voice_refused_again_and_again_points_to_reset() -> None:
    # Stored samples from another microphone, say: only --reset gets past them.
    home = household()
    home.add("Camille", "parent", "fr")
    await enrol(home, "Camille", [voice(200)] * 5)
    out = io.StringIO()
    chunks = [voice(450), voice(450, seconds=1.0), voice(450), voice(450)]
    with pytest.raises(EnrolmentStopped):  # a too-short sample in between changes nothing
        await enrol(home, "Camille", chunks, out=out)
    assert t("enrol.give_up", "fr", name="Camille") in out.getvalue()
    assert len(home.voiceprints()) == 5  # nothing added
    count, _ = await enrol(home, "Camille", [voice(450)] * 5, reset=True)
    assert count == 5


async def test_without_stored_samples_other_voices_make_it_start_again() -> None:
    # A parent reads the first two sentences to show the way, then the child reads.
    home = household()
    home.add("Camille", "child", "fr")
    chunks = [voice(200), voice(200), *[voice(450)] * MAX_VOICE_REFUSALS, *[voice(450)] * 5]
    count, printed = await enrol(home, "Camille", chunks)
    assert count == 5 and printed.count(t("enrol.start_again", "fr")) == 1
    assert t("enrol.give_up", "fr", name="Camille") not in printed
    assert printed.count(load_sentences("fr")[0]) == 2  # from the first sentence again
    assert {p.vector.tobytes() for p in home.voiceprints()} == {vector(450).tobytes()}


async def test_a_kept_sample_clears_the_refusals() -> None:
    home = household()
    home.add("Camille", "parent", "fr")
    await enrol(home, "Camille", [voice(200)] * 5)
    chunks = [voice(450), voice(450), voice(200), voice(450), *[voice(200)] * 4]
    count, printed = await enrol(home, "Camille", chunks)  # never 3 in a row: no stop
    assert count == 10 and printed.count(t("enrol.not_the_same_voice", "fr")) == 3
