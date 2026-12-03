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
