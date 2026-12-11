"""User-facing text comes from locale files (ADR 0006, ticket M0-05)."""

import ast
import logging
from pathlib import Path

import pytest

from jarvis.shared import i18n
from jarvis.shared.i18n import (
    LocaleError,
    MissingMessageError,
    MissingParameterError,
    available_languages,
    configure,
    is_phrase,
    load_catalog,
    mentions,
    placeholders,
    spoken_list,
    t,
)

SRC = Path(__file__).resolve().parent.parent / "src" / "jarvis"


# --- Lookup and fallback ----------------------------------------------------------------


def test_french_message_with_params() -> None:
    assert t("timer.started", "fr", duration="10 minutes", name="pâtes") == (
        "C'est parti pour 10 minutes, minuteur pâtes."
    )


def test_missing_language_falls_back_to_first_household_language() -> None:
    assert t("memory.not_found", "nl") == "Je ne trouve rien de tel dans ce que je sais."

    configure(languages=["en", "fr"])
    assert t("memory.not_found", "nl") == "I can't find that in what I know."


def test_requested_language_wins_over_fallback() -> None:
    configure(languages=["fr", "en"])
    assert t("memory.not_found", "en") == "I can't find that in what I know."


def test_params_may_use_any_name() -> None:
    # `t` options do not share the parameter namespace (no reserved `strict`, `fallback`...).
    assert t("timer.done", "fr", name="strict") == "Le minuteur strict est terminé."


# --- Strict in tests, warnings in production --------------------------------------------


def test_missing_key_raises_in_tests() -> None:
    with pytest.raises(MissingMessageError):
        t("does.not.exist", "fr")


def test_missing_parameter_raises_in_tests() -> None:
    with pytest.raises(MissingParameterError):
        t("timer.started", "fr", duration="10 minutes")


def test_missing_key_warns_in_production(caplog: pytest.LogCaptureFixture) -> None:
    configure(strict=False)
    with caplog.at_level(logging.WARNING, logger=i18n.__name__):
        assert t("does.not.exist", "fr") == "does.not.exist"
    [record] = caplog.records
    assert record.key == "does.not.exist"  # type: ignore[attr-defined]  # structured field


def test_missing_parameter_warns_in_production(caplog: pytest.LogCaptureFixture) -> None:
    configure(strict=False)
    with caplog.at_level(logging.WARNING, logger=i18n.__name__):
        text = t("timer.started", "fr", duration="10 minutes")
    assert text == "C'est parti pour {duration}, minuteur {name}."
    [record] = caplog.records
    assert record.key == "timer.started"  # type: ignore[attr-defined]
    assert "name" in record.parameter  # type: ignore[attr-defined]


# --- Catalogues -------------------------------------------------------------------------


def test_french_and_english_are_available() -> None:
    assert {"fr", "en"} <= set(available_languages())


def test_all_languages_share_keys_and_parameters() -> None:
    reference = load_catalog("fr")
    for lang in available_languages():
        catalog = load_catalog(lang)
        assert catalog.keys() == reference.keys(), lang
        for key, template in catalog.items():
            assert placeholders(template) == placeholders(reference[key]), f"{lang}:{key}"


def test_prototype_messages_exist() -> None:
    required = {
        "error.engine_unavailable",
        "error.not_understood",
        "tool.failed",
        "tool.unverified",
        "timer.started",
        "timer.done",
        "timer.stopped",
        "memory.saved",
        "memory.forgotten",
        "memory.not_found",
        "memory.ambiguous",
        "memory.sensitive",
        "trial.noted",
        "trial.nothing_to_note",
    }
    assert required <= load_catalog("fr").keys()


@pytest.mark.parametrize(
    "content",
    [
        "- a list\n",  # not a mapping
        "greeting: {nested: map}\n",  # not a string
        "greeting: ''\n",  # empty message
        "greeting: 'unclosed\n",  # invalid YAML
    ],
)
def test_malformed_catalog_is_reported(tmp_path: Path, content: str) -> None:
    (tmp_path / "xx").mkdir()
    (tmp_path / "xx" / "messages.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(LocaleError, match=r"messages\.yaml"):
        load_catalog("xx", tmp_path)


# --- Keys used in the code --------------------------------------------------------------


def message_keys(source: str) -> list[str]:
    """Literal keys passed to `t(...)` or `i18n.t(...)`."""
    keys = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) in {"t", "i18n.t"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            keys.append(node.args[0].value)
    return keys


def test_message_keys_scanner() -> None:
    source = 'say(t("wake.ack", lang))\ni18n.t("timer.done", lang, name=n)\nt(key, lang)'
    assert sorted(message_keys(source)) == ["timer.done", "wake.ack"]


def test_every_key_used_in_the_code_exists() -> None:
    known = load_catalog("fr").keys()
    missing = [
        f"{path.relative_to(SRC.parent)}: {key}"
        for path in sorted(SRC.rglob("*.py"))
        for key in message_keys(path.read_text(encoding="utf-8-sig"))
        if key not in known
    ]
    assert missing == [], "add these keys to every locales/<lang>/messages.yaml"


# --- Phrases said in a request (ticket P-06) -------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Souviens-toi que mon frère s'appelle Antoine.", True),
        ("souviens toi que le vélo est bleu", True),  # Whisper may drop the hyphen
        ("Jarvis, retiens que la voisine s\u2019appelle Claire.", True),
        ("NOTE QUE les clés sont dans le tiroir", True),
        ("Mon frère arrive demain soir.", False),
        ("La note de l'école est bonne.", False),  # "note" alone is not a request
        ("Je ne me souviens plus.", False),
        ("Oui, note-le.", True),
        ("C'est noté : ton frère s'appelle Antoine.", False),  # a confirmation
    ],
)
def test_mentions_finds_a_phrase_of_the_locales(text: str, expected: bool) -> None:
    assert mentions(text, "memory.remember_words", "fr") is expected


@pytest.mark.parametrize(
    ("text", "key", "other", "expected"),
    [
        # A phrase inside a longer phrase of the other list does not count (M1-01b).
        ("Ne retiens plus que je suis allergique.", "memory.remember_words", "forget", False),
        ("Ne retiens plus que je suis allergique.", "memory.forget_words", "remember", True),
        ("N'oublie pas que ma sœur arrive samedi.", "memory.forget_words", "remember", False),
        ("N'oublie pas que ma sœur arrive samedi.", "memory.remember_words", "forget", True),
        ("Retiens que le chat est gris.", "memory.remember_words", "forget", True),
        ("Oublie que le chat est gris.", "memory.forget_words", "remember", True),
    ],
)
def test_a_longer_phrase_of_another_list_outranks_a_shorter_one(
    text: str, key: str, other: str, expected: bool
) -> None:
    outranked_by = f"memory.{other}_words"
    assert mentions(text, key, "fr", outranked_by=outranked_by) is expected


@pytest.mark.parametrize("apostrophe", ["'", "\u2019", "\u2018", "\u02bc"])
def test_mentions_reads_every_apostrophe_as_one(apostrophe: str) -> None:
    # The eval judge and the live guard read the same apostrophes (review of M1-15).
    assert mentions(f"J{apostrophe}ai lancé le minuteur.", "timer.claim_words", "fr")


def test_mentions_uses_the_language_of_the_request() -> None:
    assert mentions("Please remember that the car is blue.", "memory.remember_words", "en")
    assert not mentions("The car is blue.", "memory.remember_words", "en")


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Oui !", True), ("oui, vas-y", True), ("Oui, et la météo ?", False), ("", False)],
)
def test_is_phrase_takes_the_whole_utterance(text: str, expected: bool) -> None:
    assert is_phrase(text, "intent.yes", "fr") is expected


def test_a_spoken_list_joins_the_last_two_with_and() -> None:
    assert spoken_list([], "fr") == ""
    assert spoken_list(["lait"], "fr") == "lait"
    assert spoken_list(["lait", "pain", "œufs"], "fr") == "lait, pain et œufs"
    assert spoken_list(["milk", "bread"], "en") == "milk and bread"
