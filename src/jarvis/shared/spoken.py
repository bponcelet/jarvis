"""The spoken form of a sentence, as speech synthesis gets it (ticket P-04b).

The voice reads digits well, but not what surrounds them: in Ben's session, "entre -0,3 et
2,5 °C" was read "moins, zéro, trois, degré C". The decimal separator was a pause and the
unit was read letter by letter. So, just before synthesis, the sign, the decimal separator
and the units are written as words from the locales: "moins 0 virgule 3 degré".

In French, times are written with the hour as a word too: in Ben's session of 2026-12-09,
"19:39" was read "dix-neuf… trente-neuf", "12:00" "douze zéro zéro" and "19h39"
"dix-neuf ache trente-neuf", while "19 heures 39" is read right. English times are left to
the voice ("7:39 PM" is read "seven thirty-nine PM").

Only what is spoken changes; what is shown and logged keeps the written form. Digits stay
digits, and dates and ranges ("2-3 mai") are left to the voice.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from jarvis.shared.i18n import t

# Longest first: "°C" before "°". Each unit is a message "singular|plural".
_UNITS = {"°C": "celsius", "°": "celsius", "%": "percent", "km/h": "kmh", "mm": "mm"}

_MINUS_SIGN = chr(0x2212)
_NO_BREAK_SPACES = chr(0x00A0) + chr(0x202F)
_SIGN = rf"(?P<sign>(?<![\w-])[-{_MINUS_SIGN}])?"  # a minus, not a hyphen as in "2-3 mai"
_VALUE = r"(?<![\w.,])(?P<whole>\d+)(?:(?P<sep>[.,])(?P<fraction>\d+))?(?!\w)"
_UNIT = rf"(?:[ {_NO_BREAK_SPACES}]?(?P<unit>{'|'.join(map(re.escape, _UNITS))})(?![\w/]))?"
_NUMBER = re.compile(_SIGN + _VALUE + _UNIT)

# "19:39", "19h39", "19 h 39": an hour of the day and its minutes; never spaces around ":"
# ("Étape 2 : 15 minutes" is no time). "9h", "24h/24", "48 h": hours alone. Not after a
# sign ("-3:00"), but after a hyphen ("8h-12h"). Any "h:mm" is read as a time ("Jean
# 3:16" too): in an assistant's answers, a time is by far the likeliest.
_TIME = re.compile(
    rf"(?<![\w:.,/])(?<!(?<!\w)[-+{_MINUS_SIGN}])"
    r"(?:(?P<hours>[01]?\d|2[0-3])(?::|\s?[hH]\s?)(?P<minutes>[0-5]\d)|(?P<bare>\d{1,3})\s?[hH])"
    r"(?![\w:])"
)
# Languages whose times are written as words; the others leave them to the voice.
_SPOKEN_TIMES = {"fr"}

# Whether a quantity takes the singular (CLDR plural category "one").
_SINGULAR: dict[str, Callable[[float, bool], bool]] = {
    "fr": lambda value, _whole: abs(value) < 2,
    "en": lambda value, whole: whole and abs(value) == 1,
}


def spoken_form(text: str, lang: str) -> str:
    """`text` with signs, decimal separators, units of numbers and times written as words.

    French "1 heure" and "21 heures" are read "un heure", "vingt et un heures": a limit of
    the phonemizer, as are the missing liaisons ("sept‿heures").
    """
    separator = t("speech.decimal_separator", lang)
    singular = _SINGULAR.get(lang, _SINGULAR["en"])
    one_hour, hours_word = t("speech.unit.hour", lang).split("|")

    def time(match: re.Match[str]) -> str:
        hours, minutes = int(match["hours"] or match["bare"]), match["minutes"]
        words = [str(hours), one_hour if singular(hours, True) else hours_word]
        if minutes is not None and int(minutes):
            words.append(str(int(minutes)))
        return " ".join(words)

    if lang in _SPOKEN_TIMES:
        text = _TIME.sub(time, text)

    def spoken(match: re.Match[str]) -> str:
        whole, sep, fraction = match["whole"], match["sep"], match["fraction"]
        if sep is not None and sep != separator:
            return match[0]  # "1,000" in English: a thousand, left to the voice
        words = [t("speech.minus", lang)] if match["sign"] else []
        words.append(whole)
        if fraction is not None:
            words += [t("speech.decimal", lang), fraction]
        if match["unit"] is not None:
            value = float(f"{whole}.{fraction or 0}")
            one, many = t(f"speech.unit.{_UNITS[match['unit']]}", lang).split("|")
            words.append(one if singular(value, fraction is None) else many)
        return " ".join(words)

    return _NUMBER.sub(spoken, text)
