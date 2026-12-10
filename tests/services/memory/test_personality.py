"""The system prompt built from the personality core (ticket P-07)."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.services.memory.personality import CORE_PATH, load_core, system_prompt
from jarvis.shared.i18n import t

CORE = """# Personality core

Written for people: this introduction is never sent.

## Identity

- You are {assistant_name}, the household's assistant.

## Values and limits

- Honest above all.
- TODO (Ben): more limits.

## Tone

- Calm and composed.

## Slider bounds (household layer)

| Slider | Min | Default | Max |
| --- | --- | --- | --- |
| Humour | 2 | 4 | 7 |

## Per-language style notes

- fr: Always use "vous".
  - « Bonsoir. Que puis-je faire pour vous ? »
- en: Polished British English.
  - "Good evening."
"""


TOOLS = ["donner la météo", "gérer des minuteurs", "chercher sur le web"]


def rules(name: str, lang: str, capabilities: list[str]) -> str:
    return system_prompt("", name, lang, capabilities=capabilities)


def test_the_core_comes_first_then_the_rules_of_the_language() -> None:
    prompt = system_prompt(CORE, "Alfred", "fr", capabilities=TOOLS)
    assert prompt.startswith("## Identity\n\n- You are Alfred, the household's assistant.")
    assert prompt.endswith(rules("Alfred", "fr", TOOLS))
    assert "## Values and limits\n\n- Honest above all.\n\n## Tone\n\n- Calm and composed." in (
        prompt
    )


def test_only_the_style_note_of_the_language_is_sent() -> None:
    french = system_prompt(CORE, "Jarvis", "fr", capabilities=TOOLS)
    note = '## Style\n\n- Always use "vous".\n  - « Bonsoir. Que puis-je faire pour vous ? »\n\n'
    assert note in french and "Good evening" not in french
    english = system_prompt(CORE, "Jarvis", "en", capabilities=TOOLS)
    assert '- Polished British English.\n  - "Good evening."' in english
    assert "vous" not in english


@pytest.mark.parametrize(
    "left_out", ["introduction is never sent", "TODO", "Slider", "Humour", "# Personality core"]
)
def test_notes_for_people_are_left_out(left_out: str) -> None:
    assert left_out not in system_prompt(CORE, "Jarvis", "fr", capabilities=TOOLS)


def test_a_language_without_a_note_gets_none() -> None:
    assert "## Style" not in system_prompt(
        CORE.replace("- fr:", "- nl:"), "Jarvis", "fr", capabilities=[]
    )


def test_without_a_core_only_the_rules_are_sent() -> None:
    assert rules("Jarvis", "fr", TOOLS).startswith("Tu es Jarvis, l'assistant vocal")


# --- What Jarvis can do: the loaded plugins (M1-15) -------------------------------------------


@pytest.mark.parametrize(
    ("lang", "sentence"),
    [
        (
            "fr",
            "Avec tes outils, tu peux donner la météo, gérer des minuteurs et chercher sur le web.",
        ),
        ("en", "With your tools, you can give the weather, manage timers and search the web."),
    ],
)
def test_the_rules_list_what_the_plugins_let_jarvis_do(lang: str, sentence: str) -> None:
    capabilities = {
        "fr": TOOLS,
        "en": ["give the weather", "manage timers", "search the web"],
    }[lang]
    assert sentence in rules("Jarvis", lang, capabilities)


def test_one_capability_alone() -> None:
    assert "Avec tes outils, tu peux donner la météo." in rules("Jarvis", "fr", ["donner la météo"])


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_without_plugins_jarvis_knows_it_has_no_tools(lang: str) -> None:
    prompt = rules("Jarvis", lang, [])
    assert t("prompt.no_tools", lang) in prompt
    assert t("prompt.capabilities", lang, list="").split(",")[0] not in prompt


@pytest.mark.parametrize(
    ("lang", "words"),
    [
        ("fr", ["météo", "web", "minuteur", "appareils", "rappels"]),
        ("en", ["weather", "web", "timer", "devices", "reminders"]),
    ],
)
def test_the_rules_name_no_capability_of_their_own(lang: str, words: list[str]) -> None:
    # Only the plugins say what Jarvis can do: a plugin removed, it is gone from the prompt.
    prompt = rules("Jarvis", lang, []).casefold()
    assert [word for word in words if word in prompt] == []


def test_the_name_is_the_configured_one() -> None:
    prompt = system_prompt(load_core(CORE_PATH), "Alfred", "fr", capabilities=TOOLS)
    assert "You are Alfred" in prompt and "Jarvis" not in prompt
    assert "{assistant_name}" not in prompt


def test_the_real_core_says_how_to_address_the_family() -> None:
    prompt = system_prompt(load_core(CORE_PATH), "Jarvis", "fr", capabilities=TOOLS)
    for section in ["## Identity", "## Values and limits", "## Tone", "## Style"]:
        assert section in prompt
    assert '"vous"' in prompt and "TODO" not in prompt


def test_a_missing_core_is_reported_with_its_path(tmp_path: Path) -> None:
    missing = tmp_path / "core.md"
    with pytest.raises(ValueError, match=r"personality core not found: .*core\.md"):
        load_core(missing)
