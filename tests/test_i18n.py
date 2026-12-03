import pytest

from jarvis.shared.i18n import MissingMessageError, t


def test_french_message_with_params() -> None:
    assert t("timer.started", "fr", minutes=10, name="pâtes") == (
        "C'est parti pour 10 minutes, minuteur pâtes."
    )


def test_fallback_to_french_for_missing_language() -> None:
    assert t("memory.saved", "nl") == "C'est noté."


def test_missing_key_raises_in_strict_mode() -> None:
    with pytest.raises(MissingMessageError):
        t("does.not.exist", "fr", strict=True)


def test_all_languages_share_the_same_keys() -> None:
    from jarvis.shared.i18n import _catalog

    assert set(_catalog("fr")) == set(_catalog("en"))
