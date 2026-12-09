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
        # Times (Ben's session, 2026-12-09): "19:39" was read "dix-neuf… trente-neuf".
        ("Il est 19:39.", "Il est 19 heures 39."),
        ("Il est 12:00.", "Il est 12 heures."),
        ("Il est 7:05.", "Il est 7 heures 5."),
        ("Il est 1:30.", "Il est 1 heure 30."),
        ("Il est 0:15.", "Il est 0 heure 15."),
        ("Rendez-vous à 18h30.", "Rendez-vous à 18 heures 30."),
        ("Rendez-vous à 18 h 30.", "Rendez-vous à 18 heures 30."),
        ("Le train part à 9h.", "Le train part à 9 heures."),
        ("De 8:00 à 12:30.", "De 8 heures à 12 heures 30."),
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
        "Du 2-3 mai, pour 10 personnes.",
        "Le score est de 2:1 après 25:61.",  # not a time: minutes above 59 or no hour
        "Il y a 2 hommes et 5 heures de route.",
        "Le minuteur pâtes est terminé.",
        "Le chat-huant chante.",
        "Les étapes 1, 2 et 3.",
        "",
    ],
)
def test_other_text_is_unchanged(written: str) -> None:
    assert spoken_form(written, "fr") == written


def test_english_times_are_left_to_the_voice() -> None:
    # "seven thirty-nine PM": read well as written.
    assert spoken_form("It is 7:39 PM.", "en") == "It is 7:39 PM."


def test_the_decimal_separator_is_the_language_s() -> None:
    # In English, "1,000" is a thousand: it is left to the voice.
    assert spoken_form("About 1,000 people.", "en") == "About 1,000 people."
