"""What a parent's phone shows of a call that waits for their approval (ticket M3-08,
PR 5): the manifest's `ask` sentence filled with the call's arguments, from the locales
and never in the model's words; a general sentence when there is none, or when the tool
reads its target (`resolve`: each parent's message reads it as theirs, PR 5b, in
test_approvals)."""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import PluginManifest, load_manifests
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.events import ToolCall, ToolStatus
from jarvis.shared.i18n import load_catalog, placeholders, t

LIST = {"type": "object", "properties": {"list": {"type": "string"}, "item": {"type": "string"}},
        "required": ["list", "item"]}  # fmt: skip
TIMER = {"type": "object", "properties": {"label": {"type": "string"},
                                          "minutes": {"type": "number"}},
         "required": ["label", "minutes"]}  # fmt: skip
MANIFEST = {
    "id": "shop", "version": "0.1.0", "scope": "household", "transport": "in-process",
    "entry": "x:y", "capability": {"fr": "gérer les listes", "en": "run the lists"},
    "tools": [
        {"name": "shop.add", "description": "Add an item.", "category": "lists",
         "side_effect": "reversible", "ask": "list.ask_add", "parameters": LIST},
        {"name": "shop.bare", "description": "Add, unsaid.", "category": "lists",
         "side_effect": "reversible", "parameters": LIST},
        {"name": "shop.timer", "description": "Start a timer.", "category": "timers",
         "side_effect": "reversible", "ask": "timer.ask_start", "parameters": TIMER},
        {"name": "shop.clear", "description": "Empty a list.", "category": "lists",
         "side_effect": "irreversible", "confirm": "list.confirm_clear",
         "ask": "list.ask_clear", "resolve": "shop.find",
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
        {"name": "shop.find", "description": "Find a list.", "category": "lists",
         "side_effect": "none", "hidden": True,
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
    ],
}  # fmt: skip


async def _done(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
    return ToolOutcome(ToolStatus.DONE, "done")


def shop() -> ToolRegistry:
    handlers = {tool["name"]: _done for tool in MANIFEST["tools"]}  # type: ignore[index]
    return ToolRegistry(Policy(roles={}), [(PluginManifest.model_validate(MANIFEST), handlers)])


def call(tool: str, **arguments: Any) -> ToolCall:
    return ToolCall(
        conversation_id="c", profile_id="prf_kid", tool=tool, arguments=arguments, lang="fr"
    )


def test_the_parent_reads_the_call_from_the_manifest_s_sentence() -> None:
    action = shop().approval_action(call("shop.add", list="courses", item="bonbons"), "fr")
    assert action == t("list.ask_add", "fr", list="courses", item="bonbons")
    assert "bonbons" in action and "courses" in action


def test_each_parent_reads_it_in_their_language() -> None:
    action = shop().approval_action(call("shop.add", list="courses", item="bonbons"), "en")
    assert action == t("list.ask_add", "en", list="courses", item="bonbons")


def test_a_whole_number_reads_without_a_decimal() -> None:
    action = shop().approval_action(call("shop.timer", label="pâtes", minutes=10.0), "fr")
    assert action == t("timer.ask_start", "fr", label="pâtes", minutes="10")


def test_a_long_value_is_cut() -> None:
    action = shop().approval_action(call("shop.add", list="courses", item="x" * 300), "fr")
    assert "x" * 300 not in action and "…" in action


@pytest.mark.parametrize(
    "made",
    [
        call("shop.bare", list="courses", item="bonbons"),  # no sentence
        call("shop.add", list="courses"),  # a value missing
        call("shop.add", list="courses", item=["a", "b"]),  # not text nor a number
        call("shop.add", list="courses", item=True),
        call("shop.clear", list="la liste"),  # reads its target: PR 5b
        call("shop.unknown"),
    ],
)
def test_otherwise_the_general_sentence_names_the_tool(made: ToolCall) -> None:
    assert shop().approval_action(made, "fr") == t("approval.action", "fr", tool=made.tool)


def _asked(manifest: PluginManifest) -> list[Any]:
    return [tool for tool in manifest.tools if tool.side_effect != "none" and not tool.hidden]


@pytest.mark.parametrize("manifest", load_manifests(), ids=lambda manifest: manifest.id)
def test_every_shipped_tool_a_parent_may_approve_has_its_sentence(
    manifest: PluginManifest,
) -> None:
    # Any tool that acts may be set to approval for a role (`jarvis permission set`).
    for tool in _asked(manifest):
        assert tool.ask is not None, f"{tool.name}: no `ask` sentence"
        required = set(tool.parameters.get("required", []))
        for lang in ("fr", "en"):
            sentence = load_catalog(lang).get(tool.ask)
            assert sentence is not None, f"{tool.ask} missing in {lang}"
            assert placeholders(sentence) <= required, f"{tool.ask} ({lang})"
