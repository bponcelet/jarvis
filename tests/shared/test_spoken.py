"""The spoken form of a sentence, as speech synthesis gets it (ticket P-04b).

In Ben's session, "entre -0,3 et 2,5 °C" was read "moins, zéro, trois, degré C": the
decimal comma was a pause and the unit was read letter by letter.
"""

from __future__ import annotations

import pytest

from jarvis.shared.spoken import spoken_form

NBSP, MINUS = chr(0x00A0), chr(0x2212)


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "Demain, mardi, il fera entre -0,3 et 2,5 °C, avec du brouillard.",
            "Demain, mardi, il fera entre moins 0 virgule 3 et 2 virgule 5 degrés,"
            " avec du brouillard.",
        ),
        ("Il fera 1 °C.", "Il fera 1 degré."),
        ("Il fera -0,3 °C.", "Il fera moins 0 virgule 3 degré."),
        ("Il fera 2 °C.", "Il fera 2 degrés."),
        ("Il fera -5°C cette nuit.", "Il fera moins 5 degrés cette nuit."),
        ("Il fera 12° à midi.", "Il fera 12 degrés à midi."),
        ("Il fera 2,5" + NBSP + "°C.", "Il fera 2 virgule 5 degrés."),  # no-break space
        ("Il fera " + MINUS + "3 °C.", "Il fera moins 3 degrés."),  # minus sign
        ("Risque de pluie : 40 %.", "Risque de pluie : 40 pour cent."),
        ("Vent à 25 km/h.", "Vent à 25 kilomètres heure."),
        ("Pluie : 1,2 mm.", "Pluie : 1 virgule 2 millimètre."),
        ("Pluie : 3 mm.", "Pluie : 3 millimètres."),
    ],
)
def test_french(written: str, spoken: str) -> None:
    assert spoken_form(written, "fr") == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "Tomorrow, between -0.3 and 2.5 °C.",
            "Tomorrow, between minus 0 point 3 and 2 point 5 degrees.",
        ),
        ("It will be 1 °C.", "It will be 1 degree."),
        ("Rain: 40 %, wind 25 km/h.", "Rain: 40 percent, wind 25 kilometres per hour."),
    ],
)
def test_english(written: str, spoken: str) -> None:
    assert spoken_form(written, "en") == spoken


@pytest.mark.parametrize(
    "written",
    [
        "Il est 18:30.",
        "Rendez-vous à 18h30.",
        "Du 2-3 mai, pour 10 personnes.",
        "Le minuteur pâtes est terminé.",
        "Le chat-huant chante.",
        "Les étapes 1, 2 et 3.",
        "",
    ],
)
def test_other_text_is_unchanged(written: str) -> None:
    assert spoken_form(written, "fr") == written


def test_the_decimal_separator_is_the_language_s() -> None:
    # In English, "1,000" is a thousand: it is left to the voice.
    assert spoken_form("About 1,000 people.", "en") == "About 1,000 people."
