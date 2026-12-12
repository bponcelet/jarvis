"""Voiceprints in the household database (ticket M3-03). Vectors are generated."""

from __future__ import annotations

import numpy as np

from jarvis.services.household.store import Household, NewVoiceprint


def household() -> Household:
    opened, _ = Household.open("sqlite:///:memory:")
    return opened


def samples(count: int, seed: int = 0) -> list[NewVoiceprint]:
    rng = np.random.default_rng(seed)
    return [
        NewVoiceprint(rng.standard_normal(192).astype(np.float32), 2.0 + i, 20.0 + i)
        for i in range(count)
    ]


def test_an_enrolment_is_stored_with_its_model() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    new = samples(5)
    assert home.enrol(camille.id, new, model="m1", keep=10) == 5
    stored = home.voiceprints(camille.id)
    assert [p.model for p in stored] == ["m1"] * 5
    np.testing.assert_array_equal(stored[0].vector, new[0].vector)
    assert stored[0].duration_s == 2.0 and stored[0].quality == 20.0


def test_enrolling_again_keeps_the_newest_up_to_the_limit() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    first, second = samples(5, seed=1), samples(5, seed=2)
    home.enrol(camille.id, first, model="m1", keep=8)
    # The first enrolment happened long before: its date sorts first.
    with home.engine.begin() as connection:
        connection.exec_driver_sql("UPDATE voiceprint SET created_at = '2000-01-01T00:00:00+00:00'")
    assert home.enrol(camille.id, second, model="m1", keep=8) == 8
    kept = home.voiceprints(camille.id)
    vectors = [p.vector.tobytes() for p in kept]
    assert all(s.vector.tobytes() in vectors for s in second)  # every new sample kept
    assert sum(s.vector.tobytes() in vectors for s in first) == 3  # 2 oldest dropped


def test_reset_starts_over() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, samples(5, seed=1), model="m1", keep=10)
    assert home.enrol(camille.id, samples(5, seed=2), model="m1", keep=10, reset=True) == 5


def test_voiceprints_of_another_model_are_replaced_and_flagged_until_then() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    dominique = home.add("Dominique", "adult", "fr")
    home.enrol(camille.id, samples(5, seed=1), model="old", keep=10)
    home.enrol(dominique.id, samples(5, seed=2), model="new", keep=10)
    assert [p.id for p in home.to_enrol_again("new")] == [camille.id]
    assert home.enrol(camille.id, samples(5, seed=3), model="new", keep=10) == 5
    assert {p.model for p in home.voiceprints(camille.id)} == {"new"}
    assert home.to_enrol_again("new") == []


def test_an_erased_profile_has_no_voiceprint_left() -> None:
    home = household()
    camille = home.add("Camille", "parent", "fr")
    home.enrol(camille.id, samples(5), model="m1", keep=10)
    exported = home.export(camille.id)["voiceprint"]
    assert len(exported) == 5 and exported[0]["model"] == "m1"
    home.erase(camille.id, tombstone=False)
    assert home.voiceprints() == []
