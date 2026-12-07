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

VALID = """
id: kitchen
version: 0.1.0
scope: household
transport: in-process
entry: tests.services.tool_hub.plugins:create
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
    assert {"time_and_timers", "weather", "web_search"} <= manifests.keys()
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
