"""User-facing text comes from `locales/<lang>/messages.yaml`, never from code (ADR 0006)."""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from typing import Any

import yaml

LOCALES_DIR = Path(__file__).resolve().parents[3] / "locales"
log = logging.getLogger(__name__)


class MissingMessageError(KeyError):
    pass


@cache
def _catalog(lang: str, root: Path = LOCALES_DIR) -> dict[str, str]:
    file = root / lang / "messages.yaml"
    if not file.exists():
        return {}
    data: dict[str, str] = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    return data


def t(key: str, lang: str, *, fallback: str = "fr", strict: bool = False, **params: Any) -> str:
    """Return the message `key` in `lang`, formatted with `params`.

    Falls back to `fallback` when the key is missing in `lang`. With `strict=True`
    (used in tests) a missing key raises instead of returning the key itself.
    """
    for candidate in (lang, fallback):
        template = _catalog(candidate).get(key)
        if template is not None:
            return template.format(**params)
    if strict:
        raise MissingMessageError(key)
    log.warning("missing message %r for lang %r", key, lang)
    return key
