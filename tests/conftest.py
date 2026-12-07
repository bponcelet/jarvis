"""Shared test setup."""

import os

import pytest

from jarvis.shared import i18n
from jarvis.shared.config import JarvisConfig


@pytest.fixture(autouse=True)
def strict_i18n() -> None:
    """A missing message or parameter raises in every test (ticket M0-05)."""
    i18n.configure(languages=["fr"], strict=True)


@pytest.fixture(autouse=True)
def no_local_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never read the developer's `.env` nor JARVIS* variables (ticket P-04b).

    Both take precedence over the values a test passes, and `.env` holds the household's
    real location: once it was set, the weather tests got it instead of their own.
    """
    for name in list(os.environ):
        if name.upper().startswith("JARVIS"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(JarvisConfig.model_config, "env_file", None)
