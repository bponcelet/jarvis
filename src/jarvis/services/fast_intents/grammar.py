"""Requests answered without the model (tickets M2-04, M2-05; technical spec, section 5).

A request the grammar of its language covers whole ("minuteur de dix minutes pour les
pâtes", "quelle heure est-il", "ajoute du lait à la liste de courses") becomes a tool
call at once. The orchestrator runs it
through the registry, so `policy` decides as for the model's calls (AGENTS rule 3).
Anything else, a near miss included ("mets un minuteur quand le four sera chaud"), goes
to the model as before.

The grammar is data: `locales/<lang>/fast_intents.yaml` holds the patterns, the word
lists and the number words. A new language needs that file, never code.
"""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from jarvis.shared.i18n import LOCALES_DIR

FILE = "fast_intents.yaml"
# Slots that hold a name: a timer's label, a list and its item. Each has its rules in the
# grammar file, under the slot's name in plural ("labels", "lists", "items").
NAMES = ("label", "list", "item")
# A time of day ("7 h", "six heures et demie", "midi") and a day ("demain"), for alarms
# (M2-06): their words are in the grammar file, under `clock` and `days`.
SLOTS = ("duration", "clock", "day", *NAMES)
UNITS = {"hour": 3600, "minute": 60, "second": 1}
MAX_SECONDS = 24 * 3600  # the timers plugin's bound

_APOSTROPHES = str.maketrans({chr(0x2019): "'", chr(0x2018): "'", chr(0x2BC): "'", "-": " "})
# A number ("1,5" is 1.5), or a word; an apostrophe ends its word: "d'une" is "d'", "une".
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+'?")
_PATTERN_TOKEN = re.compile(r"\{\w+\}|[\[\]()|]|[^\s\[\]()|{}]+")
_FIGURE = re.compile(r"\d+(?:(?P<mark>[.,])\d+)?")
log = logging.getLogger(__name__)


class GrammarError(ValueError):
    """A fast_intents.yaml file that cannot be used."""


def words(text: str) -> list[str]:
    """The words of `text` as the grammar compares them: "D'une demi-heure" is
    ["d'", "une", "demi", "heure"]; "1h30" is ["1", "h", "30"]."""
    return _TOKEN.findall(text.casefold().translate(_APOSTROPHES))


@dataclass(frozen=True)
class FastCall:
    """A tool call found without the model, by its dotted tool name."""

    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class _Intent:
    tool: str
    arguments: dict[str, Any]
    patterns: tuple[re.Pattern[str], ...]


@dataclass(frozen=True)
class NameRules:
    """What a name slot accepts: "les pâtes" is "pâtes"; a sentence is no name."""

    determiners: tuple[tuple[str, ...], ...] = ()
    not_words: frozenset[str] = frozenset()
    not_last: frozenset[str] = frozenset()
    max_words: int = 3
    figures: bool = False  # "6 œufs" is an item; a timer's label holds no figure
    # When set, the only names, each to the one it stands for: "commissions" is "courses".
    only: Mapping[tuple[str, ...], str] = field(default_factory=dict)


@dataclass(frozen=True)
class ClockRules:
    """How a time of day is said: "7 h", "sept heures et quart", "midi", "6 h du soir"."""

    hour_words: tuple[tuple[str, ...], ...] = ()  # "h", "heures", "o' clock"
    named: Mapping[tuple[str, ...], tuple[int, int]] = field(default_factory=dict)
    minutes: Mapping[tuple[str, ...], int] = field(default_factory=dict)  # "et quart": 15
    morning: tuple[tuple[str, ...], ...] = ()
    evening: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Grammar:
    lang: str
    intents: tuple[_Intent, ...]
    fillers: tuple[tuple[str, ...], ...]
    names: dict[str, NameRules]
    numbers: dict[tuple[str, ...], float]
    number_joiners: frozenset[str]
    units: dict[tuple[str, ...], int]
    fractions: dict[tuple[str, ...], float]
    joiners: frozenset[str]
    phrases: dict[tuple[str, ...], float]
    decimal: str = "."
    lists: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)
    clock: ClockRules = field(default_factory=ClockRules)
    days: dict[tuple[str, ...], str] = field(default_factory=dict)  # "demain": "tomorrow"


def match(text: str, lang: str, assistant_name: str = "") -> FastCall | None:
    """The tool call for `text`, when the grammar of `lang` covers all of it."""
    try:
        grammar = load_grammar(lang)
    except GrammarError as exc:  # the model answers, as without a grammar
        log.error("fast path grammar unusable: %s", exc)
        return None
    if grammar is None:
        return None
    said = _without_fillers(words(text), grammar, assistant_name)
    if not said:
        return None
    line = " ".join(said) + " "
    for intent in grammar.intents:
        for pattern in intent.patterns:
            found = pattern.fullmatch(line)
            if found is None:
                continue
            arguments = _arguments(found.groupdict(), intent, grammar)
            if arguments is not None and all(
                _said_together(found[slot], text) for slot in NAMES if found.groupdict().get(slot)
            ):
                return FastCall(intent.tool, arguments)
    return None


def parse_duration(said: list[str], lang: str) -> float | None:
    """Seconds in `said` ("une heure et demie", "1 h 30", "deux minutes trente"), or
    None when it is not a whole duration of 1 s to 24 h."""
    grammar = load_grammar(lang)
    return None if grammar is None else _duration(said, grammar)


def _arguments(
    slots: Mapping[str, str | None], intent: _Intent, grammar: Grammar
) -> dict[str, Any] | None:
    arguments = dict(intent.arguments)
    if slots.get("duration") is not None:
        seconds = _duration(str(slots["duration"]).split(), grammar)
        if seconds is None:
            return None
        arguments["minutes"] = seconds / 60
    if slots.get("clock") is not None:
        clock = _clock(str(slots["clock"]).split(), grammar)
        if clock is None:
            return None
        arguments["time"] = clock
    if slots.get("day") is not None:
        day = grammar.days.get(tuple(str(slots["day"]).split()))
        if day is None:
            return None
        arguments["day"] = day
    for slot in NAMES:
        if slots.get(slot) is not None:
            rules = grammar.names.get(slot, NameRules())
            name = _name(str(slots[slot]).split(), rules, grammar)
            if name is None:
                return None
            arguments[slot] = name
    return arguments


def _name(said: list[str], rules: NameRules, grammar: Grammar | None = None) -> str | None:
    """A timer's label, a list or an item: "les pâtes" is "pâtes". None for what reads as
    a sentence."""
    for determiner in rules.determiners:
        if tuple(said[: len(determiner)]) == determiner:
            said = said[len(determiner) :]  # "pour les" alone: a cut transcript, no label
            break
    if not said or len(said) > rules.max_words:
        return None
    if any(word in rules.not_words for word in said):
        return None
    if not rules.figures and any(word[0].isdigit() for word in said):
        return None
    if said[-1] in rules.not_last:
        return None
    if len(said) == 1 and said[0][0].isdigit():
        return None  # "15", "1,000": a figure alone, whatever its decimal mark
    if grammar is not None:
        number, end = _number(said, 0, grammar)
        if number is not None and end == len(said):
            return None  # "les deux", "15", "vingt-deux": a number alone stands for something
    if rules.only:
        return rules.only.get(tuple(said))
    return " ".join(said).replace("' ", "'")


def _said_together(name: str, text: str) -> bool:
    """Whether `name`'s words follow one another in `text` with nothing but spaces: "pain,
    du beurre" is two items, "des pâtes, enfin du riz" a correction (fourth review of
    M2-05). The grammar's words drop the comma; the text keeps it."""
    tokens = words(name)
    if not tokens:
        return True
    pattern = re.escape(tokens[0])
    for _, token in itertools.pairwise(tokens):
        pattern += r"\s*" + re.escape(token)  # "500g" is two words, said together
    return re.search(pattern, text.casefold().translate(_APOSTROPHES)) is not None


def _duration(said: list[str], grammar: Grammar) -> float | None:
    if tuple(said) in grammar.phrases:
        seconds = grammar.phrases[tuple(said)]
        return seconds if 1 <= seconds <= MAX_SECONDS else None
    total, last_unit, i = 0.0, None, 0
    while i < len(said):
        number, i = _number(said, i, grammar)
        if number is None:
            return None
        unit, i = _longest(said, i, grammar.units)
        if unit is None:
            # "1 h 30", "deux minutes trente": a last number counts in the next unit.
            smaller = [size for size in UNITS.values() if last_unit and size < last_unit]
            if i != len(said) or not smaller or last_unit is None:
                return None
            if number * max(smaller) >= last_unit:  # "1 h 90" is no duration
                return None
            total += number * max(smaller)
            break
        if last_unit is not None and unit >= last_unit:
            return None
        total += number * unit
        last_unit = unit
        fraction, i = _longest(said, i, grammar.fractions)
        if fraction is not None:
            total += fraction * unit
        if i < len(said) and said[i] in grammar.joiners:
            i += 1
            if i == len(said):
                return None
    return total if 1 <= total <= MAX_SECONDS else None


def _clock(said: list[str], grammar: Grammar) -> str | None:
    """ "HH:MM" for a time of day ("7 h 30", "sept heures et demie", "midi", "6 h du soir",
    "seven thirty pm"), or None when it is not one."""
    rules = grammar.clock
    if tuple(said) in rules.named:
        named_hour, named_minute = rules.named[tuple(said)]
        return f"{named_hour:02d}:{named_minute:02d}"
    half = None
    for name, phrases in (("am", rules.morning), ("pm", rules.evening)):
        for phrase in phrases:
            if len(said) > len(phrase) and tuple(said[-len(phrase) :]) == phrase:
                said, half = said[: -len(phrase)], name
                break
        if half:
            break
    hour, i = _hour(said, grammar)
    if hour is None:
        return None
    # "du matin", "du soir" qualify the hour as said, before "moins le quart" moves it.
    # With 12, 0 or "midi", they confuse people too ("12 at night", "12 h du soir",
    # "midi du matin"): the model asks rather than the fast path guessing.
    if half and not 1 <= hour <= 11:  # midi and minuit are 12 and 0
        return None
    if half == "pm":
        hour += 12
    minute = 0
    rest = said[i:]
    if tuple(rest) in rules.minutes:
        minute = rules.minutes[tuple(rest)]
        if minute < 0:  # "sept heures moins le quart"
            hour, minute = (hour - 1) % 24, 60 + minute
    elif rest:
        value, end = _number(rest, 0, grammar)
        if value is None or end != len(rest) or value != int(value) or not 0 <= value <= 59:
            return None
        minute = int(value)
    return f"{hour:02d}:{minute:02d}"


def _hour(said: list[str], grammar: Grammar) -> tuple[int | None, int]:
    """The hour said first ("7 h", "sept heures", "midi") and where the rest starts."""
    rules = grammar.clock
    for phrase, (hour, minute) in rules.named.items():  # "midi et demie": "midi", then
        if minute == 0 and tuple(said[: len(phrase)]) == phrase:
            return hour, len(phrase)
    value, i = _number(said, 0, grammar)
    if value is None or value != int(value) or not 0 <= value <= 23:
        return None, 0
    for phrase in rules.hour_words:
        if tuple(said[i : i + len(phrase)]) == phrase:
            i += len(phrase)
            break
    return int(value), i


def _number(said: list[str], i: int, grammar: Grammar) -> tuple[float | None, int]:
    """The number at `i` in figures or words ("vingt et un", "quatre vingt dix")."""
    if i < len(said) and said[i][0].isdigit():
        figure = _FIGURE.fullmatch(said[i])
        if figure is None or (figure["mark"] and figure["mark"] != grammar.decimal):
            return None, i  # "1,000" in English is a thousand, not one
        return float(said[i].replace(grammar.decimal, ".")), i + 1
    value, i = _longest(said, i, grammar.numbers)
    if value is None:
        return None, i
    total, last = value, value
    while True:
        j = i + 1 if i < len(said) and said[i] in grammar.number_joiners else i
        more, after = _longest(said, j, grammar.numbers)
        # Tens then units ("vingt cinq"), hundreds then tens: they add up. Teens after
        # tens only from 60 on ("soixante dix", "quatre vingt dix"), never "vingt dix".
        limit = 100 if last >= 100 else 20 if last >= 60 else 10
        if more is None or last < 20 or not more < min(last, limit):
            return total, i
        total, last, i = total + more, more, after


def _longest[T](
    said: list[str], i: int, table: Mapping[tuple[str, ...], T]
) -> tuple[T | None, int]:
    """The longest entry of `table` starting at `i`, and the index after it."""
    longest = max((len(key) for key in table), default=0)
    for size in range(min(longest, len(said) - i), 0, -1):
        found = table.get(tuple(said[i : i + size]))
        if found is not None:
            return found, i + size
    return None, i


def _without_fillers(said: list[str], grammar: Grammar, assistant_name: str) -> list[str]:
    """`said` without the assistant's name and politeness at its start and end ("Jarvis,
    …, s'il te plaît"); inside, they stay: "pour les pâtes de Jarvis" is no request."""
    name = tuple(words(assistant_name))
    edges = [phrase for phrase in [name, *grammar.fillers] if phrase]
    trimmed = True
    while trimmed and said:
        trimmed = False
        for phrase in edges:
            if tuple(said[: len(phrase)]) == phrase:
                said, trimmed = said[len(phrase) :], True
            if said and tuple(said[-len(phrase) :]) == phrase:
                said, trimmed = said[: -len(phrase)], True
    return said


@cache
def load_grammar(lang: str, root: Path = LOCALES_DIR) -> Grammar | None:
    """The grammar of `lang`; None when the language has no file. Raises `GrammarError`."""
    file = root / lang / FILE
    if not file.exists():
        return None
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise GrammarError(f"invalid YAML in {file}:\n{exc}") from None
    try:
        return _grammar(lang, data)
    except (KeyError, TypeError, ValueError, re.error) as exc:
        raise GrammarError(f"{file}: {exc}") from None


def _phrases(text: str) -> list[tuple[str, ...]]:
    return [tuple(words(phrase)) for phrase in str(text).split("|") if words(phrase)]


def _grammar(lang: str, data: dict[str, Any]) -> Grammar:
    words_lists = data.get("words") or {}
    odd = [name for name in words_lists if not isinstance(name, str)]
    if odd:  # YAML 1.1 reads on, off, yes and no as booleans
        raise ValueError(f"word list names {odd} are not text: rename or quote them")
    shadowed = [name for name in words_lists if name in SLOTS]
    if shadowed:  # {list} is the slot: a word list of that name would never be used
        raise ValueError(f"word lists {shadowed} have a slot's name: rename them")
    lists = {name: _phrases(text) for name, text in words_lists.items()}
    durations = data.get("durations") or {}
    fillers = tuple(sorted(_phrases(data.get("fillers", "")), key=len, reverse=True))
    units = {
        phrase: UNITS[unit]
        for unit, text in (durations.get("units") or {}).items()
        for phrase in _phrases(text)
    }
    days = {
        phrase: str(day)
        for day, phrases in (data.get("days") or {}).items()
        for phrase in _phrases(phrases)
    }
    # A day is one of its phrases, not any words: "à 7 h demain" cuts after "7 h".
    slot_words = {**lists, "day": list(days)}
    intents = tuple(
        _Intent(
            tool=str(tool),
            arguments=dict(spec.get("arguments") or {}),
            patterns=tuple(_compile(p, slot_words) for p in spec["patterns"]),
        )
        for tool, spec in (data.get("intents") or {}).items()
    )
    return Grammar(
        lang=lang,
        intents=intents,
        fillers=fillers,
        names={slot: _name_rules(data.get(f"{slot}s") or {}) for slot in NAMES},
        numbers=_table(durations.get("numbers")),
        number_joiners=frozenset(
            w for p in _phrases(durations.get("number_joiners", "")) for w in p
        ),
        units=units,
        fractions=_table(durations.get("fractions")),
        joiners=frozenset(w for p in _phrases(durations.get("joiners", "")) for w in p),
        phrases=_table(durations.get("phrases")),
        decimal=str(durations.get("decimal", ".")),
        lists=lists,
        clock=_clock_rules(data.get("clock") or {}),
        days=days,
    )


def _clock_rules(rules: Mapping[str, Any]) -> ClockRules:
    def times(entries: Mapping[str, Any]) -> dict[tuple[str, ...], tuple[int, int]]:
        found = {}
        for phrase, value in entries.items():
            hours, _, minutes = str(value).partition(":")
            found[tuple(words(str(phrase)))] = (int(hours), int(minutes or 0))
        return found

    def longest(key: str) -> tuple[tuple[str, ...], ...]:
        return tuple(sorted(_phrases(rules.get(key, "")), key=len, reverse=True))

    return ClockRules(
        hour_words=longest("hour_words"),
        named=times(rules.get("named") or {}),
        minutes={tuple(words(str(k))): int(v) for k, v in (rules.get("minutes") or {}).items()},
        morning=longest("morning"),
        evening=longest("evening"),
    )


def _name_rules(rules: Mapping[str, Any]) -> NameRules:
    def single(key: str) -> frozenset[str]:
        return frozenset(word for phrase in _phrases(rules.get(key, "")) for word in phrase)

    return NameRules(
        determiners=tuple(sorted(_phrases(rules.get("determiners", "")), key=len, reverse=True)),
        not_words=single("not_words"),
        not_last=single("not_last"),
        max_words=int(rules.get("max_words", 3)),
        figures=bool(rules.get("figures", False)),
        only={
            phrase: str(name)
            for name, phrases in (rules.get("only") or {}).items()
            for phrase in _phrases(phrases)
        },
    )


def _table(entries: Mapping[str, float] | None) -> dict[tuple[str, ...], float]:
    return {tuple(words(str(key))): float(value) for key, value in (entries or {}).items()}


def _compile(pattern: str, lists: Mapping[str, list[tuple[str, ...]]]) -> re.Pattern[str]:
    """A pattern as a regular expression over words, each followed by a space."""
    tokens = _PATTERN_TOKEN.findall(pattern)
    position = 0

    def alternatives(closing: str | None) -> str:
        nonlocal position
        options: list[str] = []
        current = ""
        while position < len(tokens):
            token = tokens[position]
            position += 1
            if token == closing:
                return "|".join([*options, current])
            if token == "|":
                options.append(current)
                current = ""
            elif token in "[(":
                inner = alternatives("]" if token == "[" else ")")
                current += f"(?:{inner})" + ("?" if token == "[" else "")
            elif token in "])":
                raise ValueError(f"unbalanced {token!r} in {pattern!r}")
            elif token.startswith("{"):
                current += _slot(token[1:-1], lists, pattern)
            else:
                current += "".join(re.escape(word) + " " for word in words(token))
        if closing is not None:
            raise ValueError(f"missing {closing!r} in {pattern!r}")
        return "|".join([*options, current])

    return re.compile(alternatives(None))


def _slot(name: str, lists: Mapping[str, list[tuple[str, ...]]], pattern: str) -> str:
    if name in SLOTS and name in lists:  # a slot of fixed phrases: {day}
        phrases = sorted(lists[name], key=len, reverse=True)
        options = "|".join("".join(re.escape(w) + " " for w in p) for p in phrases)
        return rf"(?P<{name}>{options or '(?!)'})"
    if name in SLOTS:
        return rf"(?P<{name}>(?:\S+ )+?)"
    if name not in lists:
        raise ValueError(f"unknown word list {{{name}}} in {pattern!r}")
    phrases = sorted(lists[name], key=len, reverse=True)
    return "(?:" + "|".join("".join(re.escape(w) + " " for w in p) for p in phrases) + ")"
