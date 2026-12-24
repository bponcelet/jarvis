"""User-facing text comes from `locales/<lang>/messages.yaml`, never from code (ADR 0006).

`t(key, lang, **params)` returns the message in `lang`, or in the household's
first language when `lang` lacks it. Call `configure(languages=...)` at startup
with the configured languages.

A missing message or parameter raises in strict mode (enabled for the whole
test suite) and only logs a warning in production, so a gap in a translation
never interrupts a conversation.
"""

from __future__ import annotations

import logging
import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

LOCALES_DIR = Path(__file__).resolve().parents[3] / "locales"
log = logging.getLogger(__name__)


class MissingMessageError(KeyError):
    """No message for this key in the requested language or the fallback (strict mode)."""


class MissingParameterError(KeyError):
    """A message needs a parameter that was not given (strict mode)."""


class LocaleError(ValueError):
    """A locale file is not a mapping of keys to non-empty strings."""


@dataclass(slots=True)
class _Settings:
    fallback: str = "fr"  # same default as `JarvisConfig.languages`
    strict: bool = False


_settings = _Settings()


def configure(*, languages: Sequence[str] | None = None, strict: bool | None = None) -> None:
    """Set the fallback to the first of `languages` and, if given, the strict mode."""
    if languages:
        _settings.fallback = languages[0]
    if strict is not None:
        _settings.strict = strict


@cache
def load_catalog(lang: str, root: Path = LOCALES_DIR) -> dict[str, str]:
    """Messages of `lang` (empty if the language has no file). Raises `LocaleError`."""
    file = root / lang / "messages.yaml"
    if not file.exists():
        return {}
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise LocaleError(f"invalid YAML in {file}:\n{exc}") from None
    if not isinstance(data, dict):
        raise LocaleError(f"{file} must be a mapping of message keys to text")
    for key, value in data.items():
        if not isinstance(value, str) or not value.strip():
            raise LocaleError(f"{file}: message {key!r} must be non-empty text")
    return {str(key): value for key, value in data.items()}


def available_languages(root: Path = LOCALES_DIR) -> list[str]:
    """Languages that have a `messages.yaml` file."""
    return sorted(p.parent.name for p in root.glob("*/messages.yaml"))


def placeholders(template: str) -> set[str]:
    """Names of the `{parameters}` a message uses."""
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


_APOSTROPHES = str.maketrans({chr(0x2019): "'", chr(0x2018): "'", chr(0x2BC): "'", "-": " "})
_NOT_A_WORD = re.compile(r"[^\w']+")


def _words(text: str) -> str:
    """Lower case, one apostrophe, hyphens as spaces: "Souviens-toi" -> "souviens toi"."""
    return " ".join(_NOT_A_WORD.sub(" ", text.casefold().translate(_APOSTROPHES)).split())


def mentions(text: str, key: str, lang: str, *, outranked_by: str | tuple[str, ...] = ()) -> bool:
    """Whether `text` holds, as whole words, one of the phrases of message `key`.

    The message lists phrases separated by |, e.g. "souviens-toi|retiens|note que".
    With `outranked_by`, a phrase found only inside a longer phrase of that other message
    (or those messages) does not count: "retiens" in "ne retiens plus" asks to forget,
    "oublie" in "n'oublie pas" asks to remember (M1-01b).
    """
    said = f" {_words(text)} "
    found = _spans(said, key, lang)
    others = (outranked_by,) if isinstance(outranked_by, str) else outranked_by
    if not others or not found:
        return bool(found)
    longer = [span for other in others for span in _spans(said, other, lang)]
    return any(
        not any(
            o_start <= start and end <= o_end and o_end - o_start > end - start
            for o_start, o_end in longer
        )
        for start, end in found
    )


def _spans(said: str, key: str, lang: str) -> list[tuple[int, int]]:
    """Where the phrases of message `key` are in `said` (padded words), as whole words."""
    spans = []
    for phrase in {_words(phrase) for phrase in t(key, lang).split("|")} - {""}:
        needle = f" {phrase} "
        start = said.find(needle)
        while start != -1:
            spans.append((start, start + len(needle)))
            start = said.find(needle, start + 1)
    return spans


def is_phrase(text: str, key: str, lang: str) -> bool:
    """Whether the whole of `text` is one of the phrases of message `key` ("Oui !")."""
    said = _words(text)
    return bool(said) and said in {_words(phrase) for phrase in t(key, lang).split("|")}


def template(key: str, lang: str) -> str | None:
    """The message `t` would format for `key`: in `lang`, else in the fallback language."""
    for candidate in dict.fromkeys((lang, _settings.fallback)):
        found = load_catalog(candidate).get(key)
        if found is not None:
            return found
    return None


def t(key: str, lang: str, /, **params: Any) -> str:
    """Return message `key` in `lang` (else in the fallback language), formatted with `params`."""
    for candidate in dict.fromkeys((lang, _settings.fallback)):
        template = load_catalog(candidate).get(key)
        if template is None:
            continue
        try:
            return template.format(**params)
        except (KeyError, IndexError) as exc:
            if _settings.strict:
                raise MissingParameterError(f"message {key!r} needs parameter {exc}") from None
            log.warning(
                "missing message parameter",
                extra={"key": key, "lang": candidate, "parameter": str(exc)},
            )
            return template
    if _settings.strict:
        raise MissingMessageError(f"no message {key!r} for {lang!r} or {_settings.fallback!r}")
    log.warning("missing message", extra={"key": key, "lang": lang})
    return key


def spoken_list(texts: Sequence[str], lang: str, conjunction: str = "and") -> str:
    """ "lait, pain et œufs": the last two joined by the language's `and` (or `or`)."""
    if len(texts) < 2:
        return "".join(texts)
    return f"{', '.join(texts[:-1])} {t(conjunction, lang)} {texts[-1]}"
