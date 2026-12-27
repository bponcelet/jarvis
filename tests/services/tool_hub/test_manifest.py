"""Plugin manifests (technical spec, section 10; ticket P-05)."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.services.tool_hub.control import CONTROL
from jarvis.services.tool_hub.manifest import (
    PLUGINS_DIR,
    ManifestError,
    load_manifest,
    load_manifests,
)
from jarvis.shared.config import JarvisConfig, LLMSettings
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
        # M2-02: MCP servers over stdio.
        (
            (
                "transport: in-process\nentry: tests.services.tool_hub.plugins:create\n",
                "transport: stdio\n",
            ),
            "command",
        ),
        (("version: 0.1.0", "version: 0.1.0\nconfig: [household]"), "config"),
        (("version: 0.1.0", "version: 0.1.0\nconfig: [llm.api_key]"), "config"),
        (("    category: timers", "    timeout_s: 0\n    category: timers"), "timeout_s"),
        (("    category: timers", "    hidden: maybe\n    category: timers"), "hidden"),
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
    # Every plugin is an MCP server over stdio: weather and web search since M2-02, the
    # timers and the memory since M2-03.
    assert all(m.transport == "stdio" for m in manifests.values())
    assert manifests["memory"].config == ("memory.db_path",)
    assert manifests["web_search"].config == ("tools.searxng_url", "tools.web_search_blocked")
    assert set(manifests["weather"].config) == {
        "household.latitude",
        "household.longitude",
        "household.timezone",
        "tools.weather_url",
    }
    # Every key a plugin names exists in Jarvis's configuration (ADR 0018).
    defaults = JarvisConfig(llm=LLMSettings(model="m"))
    for manifest in manifests.values():
        for key in manifest.config:
            section, _, name = key.partition(".")
            assert name in type(getattr(defaults, section)).model_fields, (manifest.id, key)
    assert manifests["weather"].tools[0].egress == ("api.open-meteo.com",)
    timers = manifests["time_and_timers"]
    assert {tool.name for tool in timers.tools} == {
        "time.now",
        "timer.start",
        "timer.cancel",
        "timer.list",
        "timer.stop",
        "timer.export",
        "timer.erase",
        "alarm.set",
        "alarm.list",
        "alarm.cancel",
    }
    assert all(not tool.egress for tool in timers.tools)  # nothing leaves the house
    # Rings are events, and "stop" calls the hidden stop tool (M2-03).
    assert timers.events and timers.stop == "timer.stop"
    hidden = [tool.name for tool in timers.tools if tool.hidden]
    assert hidden == ["timer.stop", "timer.export", "timer.erase"]  # spec, section 6
    categories = {tool.name: tool.category for tool in timers.tools}
    # Guests may stop any ring, never touch someone's alarm (M2-06, spec section 7).
    assert categories["timer.stop"] == "timers"
    assert {categories[n] for n in ("alarm.set", "alarm.list", "alarm.cancel")} == {"alarms"}
    stop = next(tool for tool in timers.tools if tool.name == "timer.stop")
    assert stop.timeout_s == 2  # "stop" is confirmed at once, or not at all


STDIO = VALID.replace(
    "transport: in-process\nentry: tests.services.tool_hub.plugins:create\n",
    "transport: stdio\ncommand: [python, -m, tests.services.tool_hub.server]\n"
    "config: [household.timezone]\n",
)


def test_a_stdio_plugin_names_its_command_and_its_configuration(tmp_path: Path) -> None:
    manifest = load_manifest(write(tmp_path, STDIO))
    assert manifest.command == ("python", "-m", "tests.services.tool_hub.server")
    assert manifest.config == ("household.timezone",)
    (tool,) = manifest.tools
    assert (tool.hidden, tool.timeout_s) == (False, 10.0)


def test_a_hidden_tool_and_its_timeout(tmp_path: Path) -> None:
    text = STDIO.replace(
        "    category: timers", "    hidden: true\n    timeout_s: 2.5\n    category: timers"
    )
    (tool,) = load_manifest(write(tmp_path, text)).tools
    assert (tool.hidden, tool.timeout_s) == (True, 2.5)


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
    outranked = {
        tool.name: tool.outranked_by
        for manifest in load_manifests(PLUGINS_DIR)
        for tool in manifest.tools
        if tool.outranked_by
    }
    assert outranked == {"memory.remember": "reminder.ask_words"}  # M2-07
    for lang in available_languages():
        assert {*keys.values(), *outranked.values()} <= load_catalog(lang).keys(), lang


def test_a_stop_tool_must_be_one_of_the_plugin_s_hidden_tools(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="stop"):
        load_manifest(write(tmp_path, VALID + "stop: kitchen.timer\n"))  # not hidden


def test_only_the_memory_plugin_reads_the_memory_s_settings(tmp_path: Path) -> None:
    text = STDIO.replace("config: [household.timezone]", "config: [memory.db_path]")
    with pytest.raises(ManifestError, match="memory"):
        load_manifest(write(tmp_path, text))


def test_each_confirm_sentence_is_a_message_of_every_language() -> None:
    # M3-06: without it, Jarvis would read the key aloud before an irreversible action.
    keys = {
        tool.confirm
        for manifest in load_manifests(PLUGINS_DIR)
        for tool in manifest.tools
        if tool.confirm
    }
    for lang in available_languages():
        assert keys <= load_catalog(lang).keys(), lang


RESOLVING = VALID.replace(
    "side_effect: reversible", "side_effect: irreversible\n    resolve: kitchen.find"
)
FIND = """  - name: kitchen.find
    description: Find the timer.
    hidden: true
    category: timers
    side_effect: none
    parameters:
      type: object
      properties: {label: {type: string}}
      required: [label]
"""


def test_a_restatement_may_be_resolved_by_a_hidden_tool_that_only_reads(tmp_path: Path) -> None:
    # M3-06: the plugin says what the call will act on ("courses", the list's own name),
    # not the model's words.
    manifest = load_manifest(write(tmp_path, RESOLVING + FIND))
    assert manifest.tools[0].resolve == "kitchen.find"


@pytest.mark.parametrize(
    "find",
    [
        "",  # no such tool
        FIND.replace("    hidden: true\n", ""),  # offered to the model
        FIND.replace("side_effect: none", "side_effect: reversible"),  # it acts
        FIND.replace("category: timers", "category: lists"),  # decided by another cell
    ],
)
def test_a_resolving_tool_is_a_hidden_tool_of_the_plugin_that_only_reads(
    tmp_path: Path, find: str
) -> None:
    with pytest.raises(ManifestError, match="resolve"):
        load_manifest(write(tmp_path, RESOLVING + find))


def test_an_erase_tool_is_irreversible(tmp_path: Path) -> None:
    # Review of M3-06 PR 3b: a hidden `*.erase` tool runs for the right to erasure; as
    # reversible, it would run without a confirmation and before its log line.
    erase = VALID.replace("name: kitchen.timer", "name: kitchen.erase").replace(
        "category: timers", "category: timers\n    hidden: true"
    )
    assert "kitchen.erase" in erase and "hidden: true" in erase
    with pytest.raises(ManifestError, match="irreversible"):
        load_manifest(write(tmp_path, erase))
    irreversible = erase.replace("side_effect: reversible", "side_effect: irreversible")
    load_manifest(write(tmp_path, irreversible))
    tool = irreversible[irreversible.index("  - name: kitchen.erase") :]
    second = tool.replace("kitchen.erase", "pantry.erase").split("\nnotes:")[0]
    assert second.startswith("  - name: pantry.erase")
    with pytest.raises(ManifestError, match="one hidden erase tool"):
        load_manifest(write(tmp_path, irreversible.rstrip("\n") + "\n" + second))


def test_a_plugin_folder_cannot_claim_to_be_built_in(tmp_path: Path) -> None:
    # Built-in tools are Jarvis's own, declared in code (M3-07, ADR 0018 amended).
    text = VALID.replace("transport: in-process\nentry: tests.services.tool_hub.plugins:create\n",
                         "transport: builtin\n")  # fmt: skip
    with pytest.raises(ManifestError, match="built in"):
        load_manifest(write(tmp_path, text))


def test_a_plugin_cannot_declare_a_control_tool(tmp_path: Path) -> None:
    # `control` is allowed for every role, whatever the cells: only Jarvis's own tools.
    text = VALID.replace("category: timers", "category: control")
    with pytest.raises(ManifestError, match="control"):
        load_manifest(write(tmp_path, text))


def test_the_control_tools_are_hidden_built_in_and_never_irreversible() -> None:
    assert CONTROL.transport == "builtin" and CONTROL.command is None and CONTROL.entry is None
    for tool in CONTROL.tools:
        assert tool.hidden and tool.side_effect != "irreversible"
    assert {tool.category for tool in CONTROL.tools} == {"control", "resume"}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("id: kitchen", "id: control"),
        ("name: kitchen.timer", "name: control.halt"),
        ("category: timers", "category: control"),
        ("category: timers", "category: resume"),
    ],
)
def test_the_control_names_are_jarvis_s_own(tmp_path: Path, old: str, new: str) -> None:
    with pytest.raises(ManifestError, match="control"):
        load_manifest(write(tmp_path, VALID.replace(old, new)))
