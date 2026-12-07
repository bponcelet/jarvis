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


def test_the_core_comes_first_then_the_rules_of_the_language() -> None:
    prompt = system_prompt(CORE, "Alfred", "fr")
    assert prompt.startswith("## Identity\n\n- You are Alfred, the household's assistant.")
    assert prompt.endswith(t("prompt.rules", "fr", name="Alfred"))
    assert "## Values and limits\n\n- Honest above all.\n\n## Tone\n\n- Calm and composed." in (
        prompt
    )


def test_only_the_style_note_of_the_language_is_sent() -> None:
    french = system_prompt(CORE, "Jarvis", "fr")
    note = '## Style\n\n- Always use "vous".\n  - « Bonsoir. Que puis-je faire pour vous ? »\n\n'
    assert note in french and "Good evening" not in french
    english = system_prompt(CORE, "Jarvis", "en")
    assert '- Polished British English.\n  - "Good evening."' in english
    assert "vous" not in english


@pytest.mark.parametrize(
    "left_out", ["introduction is never sent", "TODO", "Slider", "Humour", "# Personality core"]
)
def test_notes_for_people_are_left_out(left_out: str) -> None:
    assert left_out not in system_prompt(CORE, "Jarvis", "fr")


def test_a_language_without_a_note_gets_none() -> None:
    assert "## Style" not in system_prompt(CORE.replace("- fr:", "- nl:"), "Jarvis", "fr")


def test_without_a_core_only_the_rules_are_sent() -> None:
    assert system_prompt("", "Jarvis", "fr") == t("prompt.rules", "fr", name="Jarvis")


def test_the_name_is_the_configured_one() -> None:
    prompt = system_prompt(load_core(CORE_PATH), "Alfred", "fr")
    assert "You are Alfred" in prompt and "Jarvis" not in prompt
    assert "{assistant_name}" not in prompt


def test_the_real_core_says_how_to_address_the_family() -> None:
    prompt = system_prompt(load_core(CORE_PATH), "Jarvis", "fr")
    for section in ["## Identity", "## Values and limits", "## Tone", "## Style"]:
        assert section in prompt
    assert '"vous"' in prompt and "TODO" not in prompt


def test_a_missing_core_is_reported_with_its_path(tmp_path: Path) -> None:
    missing = tmp_path / "core.md"
    with pytest.raises(ValueError, match=r"personality core not found: .*core\.md"):
        load_core(missing)
