"""Timers and the time without the model (ticket M2-04; technical spec, section 5).

A request the grammar of its language covers whole ("minuteur de dix minutes pour les
pâtes", "quelle heure est-il") becomes a tool call at once. The orchestrator runs it
through the registry, so `policy` decides as for the model's calls (AGENTS rule 3).
Anything else, a near miss included ("mets un minuteur quand le four sera chaud"), goes
to the model as before.

The grammar is data: `locales/<lang>/fast_intents.yaml` holds the patterns, the word
lists and the number words. A new language needs that file, never code.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from jarvis.shared.i18n import LOCALES_DIR

FILE = "fast_intents.yaml"
SLOTS = ("duration", "label")
UNITS = {"hour": 3600, "minute": 60, "second": 1}
MAX_SECONDS = 24 * 3600  # the timers plugin's bound

_APOSTROPHES = str.maketrans({chr(0x2019): "'", chr(0x2018): "'", chr(0x2BC): "'", "-": " "})
# A number ("1,5" is 1.5), or a word; an apostrophe ends its word: "d'une" is "d'", "une".
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+'?")
_PATTERN_TOKEN = re.compile(r"\{\w+\}|[\[\]()|]|[^\s\[\]()|{}]+")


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
class Grammar:
    lang: str
    intents: tuple[_Intent, ...]
    fillers: re.Pattern[str] | None
    determiners: tuple[tuple[str, ...], ...]
    not_label_words: frozenset[str]
    max_label_words: int
    numbers: dict[tuple[str, ...], float]
    number_joiners: frozenset[str]
    units: dict[tuple[str, ...], int]
    fractions: dict[tuple[str, ...], float]
    joiners: frozenset[str]
    phrases: dict[tuple[str, ...], float]
    lists: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)


def match(text: str, lang: str, assistant_name: str = "") -> FastCall | None:
    """The tool call for `text`, when the grammar of `lang` covers all of it."""
    grammar = load_grammar(lang)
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
            if arguments is not None:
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
    if slots.get("label") is not None:
        label = _label(str(slots["label"]).split(), grammar)
        if label is None:
            return None
        arguments["label"] = label
    return arguments


def _label(said: list[str], grammar: Grammar) -> str | None:
    """A timer's name: "les pâtes" is "pâtes". None for what reads as a sentence."""
    for determiner in grammar.determiners:
        if tuple(said[: len(determiner)]) == determiner and len(said) > len(determiner):
            said = said[len(determiner) :]
            break
    if not said or len(said) > grammar.max_label_words:
        return None
    if any(word in grammar.not_label_words or word[0].isdigit() for word in said):
        return None
    return " ".join(said).replace("' ", "'")


def _duration(said: list[str], grammar: Grammar) -> float | None:
    if tuple(said) in grammar.phrases:
        seconds = grammar.phrases[tuple(said)]
        return seconds if 0 < seconds <= MAX_SECONDS else None
    total, last_unit, i = 0.0, None, 0
    while i < len(said):
        number, i = _number(said, i, grammar)
        if number is None:
            return None
        unit, i = _longest(said, i, grammar.units)
        if unit is None:
            # "1 h 30", "deux minutes trente": a last number counts in the next unit.
            smaller = [size for size in UNITS.values() if last_unit and size < last_unit]
            if i != len(said) or not smaller:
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
    return total if 0 < total <= MAX_SECONDS else None


def _number(said: list[str], i: int, grammar: Grammar) -> tuple[float | None, int]:
    """The number at `i` in figures or words ("vingt et un", "quatre vingt dix")."""
    if i < len(said) and said[i][0].isdigit():
        return float(said[i].replace(",", ".")), i + 1
    value, i = _longest(said, i, grammar.numbers)
    if value is None:
        return None, i
    total, last = value, value
    while True:
        j = i + 1 if i < len(said) and said[i] in grammar.number_joiners else i
        more, after = _longest(said, j, grammar.numbers)
        # Tens then units or teens ("soixante dix"), hundreds then tens: they add up.
        if more is None or not (more < last and (more < 20 if last < 100 else more < 100)):
            return total, i
        if last < 20:
            return total, i
        total, last, i = total + more, more, after


def _longest[T](
    said: list[str], i: int, table: Mapping[tuple[str, ...], T]
) -> tuple[T | None, int]:
    """The longest entry of `table` starting at `i`, and the index after it."""
    for size in range(min(4, len(said) - i), 0, -1):
        found = table.get(tuple(said[i : i + size]))
        if found is not None:
            return found, i + size
    return None, i


def _without_fillers(said: list[str], grammar: Grammar, assistant_name: str) -> list[str]:
    name = words(assistant_name)
    if name:
        kept, i = [], 0
        while i < len(said):
            if said[i : i + len(name)] == name:
                i += len(name)
                continue
            kept.append(said[i])
            i += 1
        said = kept
    if grammar.fillers is None:
        return said
    return grammar.fillers.sub(" ", " " + " ".join(said) + " ").split()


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
    lists = {name: _phrases(text) for name, text in (data.get("words") or {}).items()}
    labels = data.get("labels") or {}
    durations = data.get("durations") or {}
    fillers = _phrases(data.get("fillers", ""))
    filler_pattern = (
        re.compile(
            "(?<= )(?:"
            + "|".join(re.escape(" ".join(p)) for p in sorted(fillers, key=len, reverse=True))
            + ")(?= )"
        )
        if fillers
        else None
    )
    units = {
        phrase: UNITS[unit]
        for unit, text in (durations.get("units") or {}).items()
        for phrase in _phrases(text)
    }
    intents = tuple(
        _Intent(
            tool=str(tool),
            arguments=dict(spec.get("arguments") or {}),
            patterns=tuple(_compile(p, lists) for p in spec["patterns"]),
        )
        for tool, spec in (data.get("intents") or {}).items()
    )
    return Grammar(
        lang=lang,
        intents=intents,
        fillers=filler_pattern,
        determiners=tuple(sorted(_phrases(labels.get("determiners", "")), key=len, reverse=True)),
        not_label_words=frozenset(w for p in _phrases(labels.get("not_words", "")) for w in p),
        max_label_words=int(labels.get("max_words", 3)),
        numbers=_table(durations.get("numbers")),
        number_joiners=frozenset(
            w for p in _phrases(durations.get("number_joiners", "")) for w in p
        ),
        units=units,
        fractions=_table(durations.get("fractions")),
        joiners=frozenset(w for p in _phrases(durations.get("joiners", "")) for w in p),
        phrases=_table(durations.get("phrases")),
        lists=lists,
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
    if name in SLOTS:
        return rf"(?P<{name}>(?:\S+ )+?)"
    if name not in lists:
        raise ValueError(f"unknown word list {{{name}}} in {pattern!r}")
    phrases = sorted(lists[name], key=len, reverse=True)
    return "(?:" + "|".join("".join(re.escape(w) + " " for w in p) for p in phrases) + ")"
