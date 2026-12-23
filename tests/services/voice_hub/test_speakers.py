"""Who is speaking (ticket M3-04). Voices are generated tones (the fake encoder maps a
pitch to a fixed vector); names are neutral."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.exc import OperationalError

from jarvis.backends.fake import FakeSpeakerEncoder, FakeVoiceActivityDetector, voice_vector
from jarvis.services.household.store import (
    EnrolledVoice,
    Household,
    LiveVoiceprints,
    NewVoiceprint,
)
from jarvis.services.voice_hub.speakers import (
    ROLES_BY_PRIVILEGE,
    Identity,
    Outcome,
    SpeakerIdentifier,
    TurnSpeaker,
    decide,
    named,
)
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import AudioChunk

RATE = 16_000
MODEL = FakeSpeakerEncoder().model_id
SETTINGS = SpeakerIdSettings(backend="fake", threshold=0.6, margin=0.1)


def voice(pitch: float, seconds: float = 2.0) -> AudioChunk:
    time = np.arange(int(RATE * seconds)) / RATE
    return AudioChunk((0.3 * np.sin(2 * np.pi * pitch * time)).astype(np.float32), RATE)


def prints(vector: np.ndarray, count: int = 5) -> list[NewVoiceprint]:
    return [NewVoiceprint(vector, 2.0, 20.0) for _ in range(count)]


def unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def members(voices: LiveVoiceprints) -> Mapping[str, EnrolledVoice]:
    found = voices()
    assert found is not None
    return found.members


def household() -> Household:
    opened, _ = Household.open("sqlite:///:memory:")
    return opened


def identifier(home: Household, encoder: FakeSpeakerEncoder | None = None) -> SpeakerIdentifier:
    return SpeakerIdentifier.for_household(encoder or FakeSpeakerEncoder(), home, SETTINGS)


# The decision


def test_the_best_profile_over_the_threshold_and_ahead_by_the_margin_is_the_speaker() -> None:
    identity = decide(
        {"prf_a": ("parent", 0.82), "prf_b": ("child", 0.31)}, threshold=0.6, margin=0.1
    )
    assert identity == Identity(Outcome.RECOGNISED, "prf_a", "parent", 0.82)


def test_under_the_threshold_the_turn_is_a_guest_s() -> None:
    identity = decide({"prf_a": ("parent", 0.55)}, threshold=0.6, margin=0.1)
    assert identity == Identity(Outcome.UNKNOWN, None, "guest", 0.55)


def test_two_close_members_take_the_less_privileged_role_and_no_profile() -> None:
    # A child is never taken for a parent with a close voice.
    for best, second in (("parent", "child"), ("child", "parent")):
        identity = decide(
            {"prf_a": (best, 0.80), "prf_b": (second, 0.75)}, threshold=0.6, margin=0.1
        )
        assert identity == Identity(Outcome.CLOSE, None, "child", 0.80, close=("prf_a", "prf_b"))


def test_every_close_profile_counts_not_only_the_second() -> None:
    # A child scoring near two adults keeps the child's role.
    identity = decide(
        {"prf_p": ("parent", 0.80), "prf_a": ("adult", 0.79), "prf_c": ("child", 0.74)},
        threshold=0.65,
        margin=0.1,
    )
    assert identity == Identity(
        Outcome.CLOSE, None, "child", 0.80, close=("prf_p", "prf_a", "prf_c")
    )


def test_a_score_that_is_not_a_number_makes_the_turn_a_guest_s() -> None:
    # Leaving the damaged profile out could take its owner for the other member.
    nan = float("nan")
    identity = decide(
        {"prf_a": ("child", nan), "prf_b": ("parent", 0.9)}, threshold=0.6, margin=0.1
    )
    assert identity == Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)


def test_with_no_margin_an_exact_tie_is_still_close() -> None:
    identity = decide(
        {"prf_a": ("parent", 0.8), "prf_b": ("child", 0.8)}, threshold=0.6, margin=0.0
    )
    assert (identity.outcome, identity.role) == (Outcome.CLOSE, "child")


def test_a_stranger_s_negative_score_is_clamped() -> None:
    identity = decide({"prf_a": ("adult", -0.2)}, threshold=0.6, margin=0.1)
    assert identity.role == "guest" and identity.confidence == 0.0


def test_nobody_enrolled_keeps_the_default_role() -> None:
    assert decide({}, threshold=0.6, margin=0.1) == Identity(
        Outcome.NOBODY_ENROLLED, None, None, 0.0
    )


def test_roles_from_the_least_privileged() -> None:
    assert ROLES_BY_PRIVILEGE == ("guest", "child", "teen", "adult", "parent")


# The identifier, on the household's voiceprints


async def test_a_member_is_recognised() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    alpha = home.add("Alpha", "child", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    home.enrol(alpha.id, prints(voice_vector(300)), model=MODEL, keep=10)
    identity = await identifier(home).identify(voice(300), speech_s=2.0)
    assert (identity.outcome, identity.profile_id, identity.role) == (
        Outcome.RECOGNISED,
        alpha.id,
        "child",
    )
    assert identity.confidence == pytest.approx(1.0, abs=1e-5)
    assert identity.vector is not None  # in memory, for "qui me parle ?"


async def test_a_stranger_is_a_guest() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    identity = await identifier(home).identify(voice(450), speech_s=2.0)
    assert (identity.outcome, identity.profile_id, identity.role) == (
        Outcome.UNKNOWN,
        None,
        "guest",
    )


async def test_two_close_members_give_the_less_privileged_role() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    beta = home.add("Beta", "teen", "fr")
    near = voice_vector(200) + 0.05 * voice_vector(999)  # a sibling's close voice
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    home.enrol(beta.id, prints(unit(near)), model=MODEL, keep=10)
    identity = await identifier(home).identify(voice(200), speech_s=2.0)
    assert (identity.outcome, identity.profile_id, identity.role) == (Outcome.CLOSE, None, "teen")


class CountingEncoder(FakeSpeakerEncoder):
    def __init__(self, *, available: bool = True) -> None:
        super().__init__(available=available)
        self.calls = 0

    async def embed(self, audio: AudioChunk) -> np.ndarray:
        self.calls += 1
        return await super().embed(audio)


async def test_a_short_reply_is_a_guest_s_and_is_not_embedded() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    encoder = CountingEncoder()
    identity = await identifier(home, encoder).identify(voice(200, 0.6), speech_s=0.6)
    assert (identity.outcome, identity.role, encoder.calls) == (Outcome.TOO_SHORT, "guest", 0)


async def test_with_nobody_enrolled_nothing_is_embedded_and_the_default_role_stays() -> None:
    home = household()
    home.add("Camille", "parent", "fr")  # a profile, but no voiceprint
    encoder = CountingEncoder()
    identity = await identifier(home, encoder).identify(voice(200), speech_s=2.0)
    assert (identity.outcome, identity.role, encoder.calls) == (
        Outcome.NOBODY_ENROLLED,
        None,
        0,
    )


async def test_an_erased_member_s_voiceprints_are_not_compared() -> None:
    home = household()
    gamma = home.add("Gamma", "adult", "fr")
    home.enrol(gamma.id, prints(voice_vector(300)), model=MODEL, keep=10)
    home.erase(gamma.id, tombstone=True)
    identity = await identifier(home).identify(voice(300), speech_s=2.0)
    assert identity.outcome is Outcome.NOBODY_ENROLLED


async def test_voiceprints_of_another_model_only_make_every_voice_a_guest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A new model or front end: enrolled, but nothing to compare until enrolled again.
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model="another-model", keep=10)
    found = identifier(home)
    for _ in range(2):
        identity = await found.identify(voice(200), speech_s=2.0)
        assert (identity.outcome, identity.role) == (Outcome.UNAVAILABLE, "guest")
    assert caplog.text.count("enrol again") == 1


async def test_while_a_member_is_on_another_model_every_voice_is_a_guest_s() -> None:
    # The child, not yet enrolled again, could otherwise be taken for the parent.
    home = household()
    camille = home.add("Camille", "parent", "fr")
    alpha = home.add("Alpha", "child", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    home.enrol(alpha.id, prints(voice_vector(201)), model="another-model", keep=10)
    found = identifier(home)
    identity = await found.identify(voice(200), speech_s=2.0)
    assert (identity.outcome, identity.role) == (Outcome.UNAVAILABLE, "guest")
    home.enrol(alpha.id, prints(voice_vector(300)), model=MODEL, keep=10)  # enrolled again
    identity = await found.identify(voice(200), speech_s=2.0)
    assert (identity.outcome, identity.profile_id) == (Outcome.RECOGNISED, camille.id)


async def test_a_damaged_voiceprint_makes_the_turn_a_guest_s() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    with home.engine.begin() as connection:
        connection.exec_driver_sql("UPDATE voiceprint SET vector = x'00010203040506'")
    home.voices(MODEL).invalidate()
    identity = await identifier(home).identify(voice(200), speech_s=2.0)
    assert (identity.outcome, identity.role) == (Outcome.UNAVAILABLE, "guest")


async def test_an_encoder_that_fails_makes_the_turn_a_guest_s(
    caplog: pytest.LogCaptureFixture,
) -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    identity = await identifier(home, FakeSpeakerEncoder(available=False)).identify(
        voice(200), speech_s=2.0
    )
    assert (identity.outcome, identity.profile_id, identity.role) == (
        Outcome.UNAVAILABLE,
        None,
        "guest",
    )
    assert "EngineUnavailableError" in caplog.text


async def test_unreadable_voiceprints_make_the_turn_a_guest_s(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    voices = home.voices(MODEL)

    def locked(*args: object, **kwargs: object) -> None:
        raise OperationalError("SELECT", {}, Exception("database is locked"))

    voices.invalidate()
    monkeypatch.setattr(voices._connection, "execute", locked)
    identity = await identifier(home).identify(voice(200), speech_s=2.0)
    assert (identity.outcome, identity.role) == (Outcome.UNAVAILABLE, "guest")
    assert "voiceprints unreadable" in caplog.text


# The voiceprints, live


def test_an_enrolment_by_another_process_is_seen_at_the_next_turn(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.db').as_posix()}"
    running, _ = Household.open(url)
    command, _ = Household.open(url)  # `jarvis enrol`, in another process
    try:
        voices = running.voices(MODEL)
        assert members(voices) == {}
        camille = command.add("Camille", "adult", "fr")
        command.enrol(camille.id, prints(voice_vector(200), 3), model=MODEL, keep=10)
        seen = members(voices)
        assert list(seen) == [camille.id]
        enrolled: EnrolledVoice = seen[camille.id]
        assert enrolled.role == "adult" and enrolled.vectors.shape == (3, 192)
        command.set_role(camille.id, "parent")
        assert members(voices)[camille.id].role == "parent"
    finally:
        running.close()
        command.close()


def test_the_same_process_s_writes_are_seen_at_once() -> None:
    home = household()  # one in-memory connection: no data_version change to see
    voices = home.voices(MODEL)
    assert members(voices) == {}
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200), 2), model=MODEL, keep=10)
    assert list(members(voices)) == [camille.id]
    home.erase(camille.id, tombstone=False)
    assert members(voices) == {}


def test_the_shared_voiceprints_cannot_be_changed_by_a_caller() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200), 2), model=MODEL, keep=10)
    seen = members(home.voices(MODEL))
    with pytest.raises(TypeError):
        seen[camille.id] = seen[camille.id]  # type: ignore[index]
    with pytest.raises(ValueError):
        seen[camille.id].vectors[0, 0] = 1.0


async def test_a_later_model_change_is_told_again(caplog: pytest.LogCaptureFixture) -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model="old-model", keep=10)
    found = identifier(home)
    await found.identify(voice(200), speech_s=2.0)
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)  # enrolled again
    assert (await found.identify(voice(200), speech_s=2.0)).outcome is Outcome.RECOGNISED
    alpha = home.add("Alpha", "child", "fr")  # enrolled with an old model meanwhile
    home.enrol(alpha.id, prints(voice_vector(300)), model="old-model", keep=10)
    assert (await found.identify(voice(200), speech_s=2.0)).outcome is Outcome.UNAVAILABLE
    assert caplog.text.count("enrol again") == 2


# The speaker of a turn: its speech measured, then identified (M3-04)


def silence_then(pitch: float, speech_s: float) -> AudioChunk:
    spoken = voice(pitch, speech_s).samples
    return AudioChunk(np.concatenate([np.zeros(RATE * 2, np.float32), spoken]), RATE)


async def test_a_turn_s_speech_is_measured_before_identifying() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    speaker = TurnSpeaker(identifier(home), FakeVoiceActivityDetector(), 0.5)
    recognised = await speaker(silence_then(200, 1.5))  # 3.5 s of audio, 1.5 s of speech
    assert (recognised.outcome, recognised.profile_id) == (Outcome.RECOGNISED, camille.id)
    assert recognised.speech_s == pytest.approx(1.5, abs=0.1)  # what "qui me parle ?" needs
    short = await speaker(silence_then(200, 0.6))  # "oui": too short, whatever its length
    assert (short.outcome, short.role) == (Outcome.TOO_SHORT, "guest")


async def test_a_detector_that_fails_makes_the_turn_a_guest_s() -> None:
    class Broken(FakeVoiceActivityDetector):
        def probability(self, frame: np.ndarray) -> float:
            raise RuntimeError("broken")

    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, prints(voice_vector(200)), model=MODEL, keep=10)
    identity = await TurnSpeaker(identifier(home), Broken(), 0.5)(voice(200))
    assert (identity.outcome, identity.role) == (Outcome.UNAVAILABLE, "guest")


# --- "qui me parle ?" (M3-04, PR 6) ----------------------------------------------------


def test_same_voice_compares_two_turns_and_passes_when_one_was_not_embedded() -> None:
    a, b = unit(voice_vector(200)), unit(voice_vector(320))
    turn = Identity(Outcome.RECOGNISED, "prf_a", "adult", 0.9, vector=a)
    assert turn.same_voice(a, 0.65) and not turn.same_voice(b, 0.65)
    assert turn.same_voice(None, 0.65)  # the request was too short to embed
    assert Identity(Outcome.TOO_SHORT, None, "guest", 0.0).same_voice(a, 0.65)


def test_the_name_said_picks_one_profile() -> None:
    names = {"prf_a": "Camille", "prf_b": "Éta", "prf_c": "Alph", "prf_d": "Beta-Gamma"}
    assert named("C'est Camille qui parle.", names) == "prf_a"
    assert named("c'est eta", names) == "prf_b"  # case and accents aside
    assert named("C'est Alpha qui parle.", names) is None  # a whole word only
    assert named("Ici Beta Gamma.", names) == "prf_d"  # however the words are joined
    assert named("Camille ou Éta", names) is None  # two names: neither
    assert named("Quel temps fera-t-il ?", names) is None
