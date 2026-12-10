"""Plugin manifests (technical spec, section 10; ticket P-05)."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.services.tool_hub.manifest import (
    PLUGINS_DIR,
    ManifestError,
    load_manifest,
    load_manifests,
)
from jarvis.shared.i18n import available_languages, load_catalog

VALID = """
id: kitchen
version: 0.1.0
scope: household
transport: in-process
entry: tests.services.tool_hub.plugins:create
capability:
  fr: gérer la cuisine
  en: run the kitchen
tools:
  - name: kitchen.timer
    description: Start a timer.
    category: timers
    side_effect: reversible
    parameters:
      type: object
      properties: {label: {type: string}}
      required: [label]
"""


def write(folder: Path, text: str) -> Path:
    path = folder / "manifest.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_valid_manifest(tmp_path: Path) -> None:
    manifest = load_manifest(write(tmp_path, VALID))
    (tool,) = manifest.tools
    assert manifest.id == "kitchen" and manifest.transport == "in-process"
    assert (tool.name, tool.category, tool.side_effect, tool.egress) == (
        "kitchen.timer",
        "timers",
        "reversible",
        (),
    )
    assert tool.model_name == "kitchen_timer"  # function names cannot hold dots
    assert manifest.capability == {"fr": "gérer la cuisine", "en": "run the kitchen"}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (("side_effect: reversible", "side_effect: sometimes"), "side_effect"),
        (("kitchen.timer", "Kitchen Timer"), "name"),
        (("transport: in-process", "transport: carrier-pigeon"), "transport"),
        (("entry: tests.services.tool_hub.plugins:create\n", ""), "entry"),
        (("{label: {type: string}}", "{name: {type: string}}"), "name"),
        (("category: timers", "category: ''"), "category"),
        (("version: 0.1.0", "version: 0.1.0\ncolour: blue"), "colour"),
        # M1-15: what the plugin lets Jarvis do, for the system prompt.
        (("capability:\n  fr: gérer la cuisine\n  en: run the kitchen\n", ""), "capability"),
        (("  fr: gérer la cuisine\n  en: run the kitchen\n", "  fr: ''\n"), "capability"),
        (("  fr: gérer la cuisine", "  french: gérer la cuisine"), "capability"),
        (("  fr: gérer la cuisine", "  fr: gérer <data> la cuisine"), "capability"),
        # YAML escapes: a line separator, then a carriage return, inside the phrase.
        (("  fr: gérer la cuisine", '  fr: "gérer\\u2028la cuisine"'), "capability"),
        (("  fr: gérer la cuisine", '  fr: "gérer\\rla cuisine"'), "capability"),
        (("  fr: gérer la cuisine", "  fr: " + "gérer la cuisine " * 6), "capability"),
        # M2-01: examples help choose the tool; they are never shown to the model.
        (
            (
                "    category: timers",
                "    examples: {french: [Lance un minuteur]}\n    category: timers",
            ),
            "examples",
        ),
        (("    category: timers", "    examples: {fr: ['']}\n    category: timers"), "examples"),
    ],
)
def test_invalid_manifests_name_the_file_and_the_problem(
    tmp_path: Path, change: tuple[str, str], expected: str
) -> None:
    path = write(tmp_path, VALID.replace(*change))
    with pytest.raises(ManifestError) as excinfo:
        load_manifest(path)
    assert str(path) in str(excinfo.value) and expected in str(excinfo.value)


def test_a_parameter_called_name_is_refused(tmp_path: Path) -> None:
    # Ollama 0.21 drops a Mistral tool call whose arguments hold a "name" key, silently.
    path = write(tmp_path, VALID.replace("{label: {type: string}}", "{name: {type: string}}"))
    with pytest.raises(ManifestError, match="Ollama"):
        load_manifest(path)


def test_a_tool_needs_a_required_parameter(tmp_path: Path) -> None:
    # Mistral writes nothing after [ARGS] for a tool without one; Ollama 0.21 then drops
    # the call silently (P-05). A required parameter makes the model write its arguments.
    path = write(tmp_path, VALID.replace("      required: [label]\n", ""))
    with pytest.raises(ManifestError, match="required"):
        load_manifest(path)


def test_a_comma_that_cuts_a_description_is_refused(tmp_path: Path) -> None:
    # "{description: The query, in the user's language.}" made a key without a value (P-05).
    broken = "{label: {type: string, description: The label, in the user's language.}}"
    path = write(tmp_path, VALID.replace("{label: {type: string}}", broken))
    with pytest.raises(ManifestError, match="no value"):
        load_manifest(path)


def test_the_repository_manifests_load() -> None:
    manifests = {manifest.id: manifest for manifest in load_manifests(PLUGINS_DIR)}
    assert {"time_and_timers", "weather", "web_search", "memory"} <= manifests.keys()
    assert all(manifest.transport == "in-process" for manifest in manifests.values())
    assert manifests["weather"].tools[0].egress == ("api.open-meteo.com",)
    timers = manifests["time_and_timers"]
    assert {tool.name for tool in timers.tools} == {
        "time.now",
        "timer.start",
        "timer.cancel",
        "timer.list",
    }
    assert all(not tool.egress for tool in timers.tools)  # nothing leaves the house


def test_a_tool_may_give_examples_per_language(tmp_path: Path) -> None:
    text = VALID.replace(
        "    category: timers",
        "    examples: {fr: [Lance un minuteur, Préviens-moi]}\n    category: timers",
    )
    (tool,) = load_manifest(write(tmp_path, text)).tools
    assert tool.examples == {"fr": ("Lance un minuteur", "Préviens-moi")}
    assert load_manifest(write(tmp_path, VALID)).tools[0].examples == {}


def test_forgetting_is_irreversible_and_remembering_is_not() -> None:
    (memory,) = [m for m in load_manifests(PLUGINS_DIR) if m.id == "memory"]
    effects = {tool.name: (tool.category, tool.side_effect) for tool in memory.tools}
    assert effects == {
        "memory.remember": ("memory", "reversible"),
        "memory.forget": ("memory", "irreversible"),
    }
    assert all(tool.egress == () for tool in memory.tools)


def test_the_repository_plugins_say_what_they_let_jarvis_do_in_every_language() -> None:
    # M1-15: the system prompt lists what the loaded plugins can do, and nothing else.
    for manifest in load_manifests(PLUGINS_DIR):
        assert set(manifest.capability) == set(available_languages()), manifest.id


def test_offered_when_names_messages_of_every_language() -> None:
    # P-06: memory.remember is offered only when the request asks to remember.
    keys = {
        tool.name: tool.offered_when
        for manifest in load_manifests(PLUGINS_DIR)
        for tool in manifest.tools
        if tool.offered_when
    }
    assert keys == {
        "memory.remember": "memory.remember_words",
        "memory.forget": "memory.forget_words",
    }
    for lang in available_languages():
        assert set(keys.values()) <= load_catalog(lang).keys(), lang
