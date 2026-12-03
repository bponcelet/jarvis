"""Shared test setup."""

import pytest

from jarvis.shared import i18n


@pytest.fixture(autouse=True)
def strict_i18n() -> None:
    """A missing message or parameter raises in every test (ticket M0-05)."""
    i18n.configure(languages=["fr"], strict=True)
