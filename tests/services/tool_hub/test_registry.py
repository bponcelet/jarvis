"""`tool-hub` registry: offers allowed tools, runs only what `policy` allowed (ticket P-05)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from jarvis.services.memory.store import FactStore
from jarvis.services.policy.policy import Policy
from jarvis.services.scheduler.timers import Timer, Timers
from jarvis.services.tool_hub.manifest import ManifestError
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import MAX_TOOLS, ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ActionDecision, Decision, ToolStatus

from . import plugins

MANIFEST = """
id: kitchen
version: 0.1.0
scope: household
transport: in-process
entry: tests.services.tool_hub.plugins:create
capability: {fr: gérer la cuisine, en: run the kitchen}
tools:
  - name: kitchen.timer
    description: Start a timer.
    category: timers
    side_effect: reversible
    parameters: {type: object, properties: {label: {type: string}}, required: [label]}
  - name: kitchen.broken
    description: Always fails.
    category: info
    side_effect: none
    parameters: {type: object, properties: {secret: {type: string}}, required: [secret]}
  - name: kitchen.secret
    description: Not for guests.
    category: messages
    side_effect: reversible
    parameters: {type: object, properties: {to: {type: string}}, required: [to]}
"""
REMOTE = """
id: remote
version: 0.1.0
scope: household
transport: stdio
command: [python, -m, nowhere]
capability: {fr: faire une chose lointaine, en: do a remote thing}
tools:
  - name: remote.thing
    description: x
    category: info
    side_effect: none
    parameters: {type: object, properties: {q: {type: string}}, required: [q]}
"""


@pytest.fixture
def plugin_dir(tmp_path: Path) -> Path:
    for name, text in {"kitchen": MANIFEST, "remote": REMOTE}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def services() -> PluginServices:
    return PluginServices(config=JarvisConfig(llm=LLMSettings(model="m")), timers=None)


def registry(plugin_dir: Path, **policy: object) -> ToolRegistry:
    plugins.CALLS.clear()
    return ToolRegistry.load(services(), directory=plugin_dir, policy=Policy(**policy))  # type: ignore[arg-type]


def request(name: str = "kitchen_timer", **arguments: object) -> ToolCallRequest:
    return ToolCallRequest(id="c1", name=name, arguments=dict(arguments))


def test_in_process_plugins_are_loaded_and_stdio_ones_wait_for_m2(
    plugin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    tools = registry(plugin_dir)
    assert [spec.name for spec in tools.specs(None)] == [
        "kitchen_timer",
        "kitchen_broken",
        "kitchen_secret",
    ]
    assert tools.specs(None)[0].parameters["required"] == ["label"]
    assert any("remote" in record.getMessage() for record in caplog.records)


GARDEN = """
id: garden
version: 0.1.0
scope: household
transport: in-process
entry: tests.services.tool_hub.plugins:create_garden
capability: {fr: arroser le jardin, en: water the garden}
tools:
  - name: garden.water
    description: Water the garden.
    category: messages
    side_effect: reversible
    parameters: {type: object, properties: {zone: {type: string}}, required: [zone]}
"""


def with_garden(plugin_dir: Path) -> Path:
    (plugin_dir / "garden").mkdir()
    (plugin_dir / "garden" / "manifest.yaml").write_text(GARDEN, encoding="utf-8")
    return plugin_dir


def test_capabilities_are_those_of_the_loaded_plugins_in_the_language(
    plugin_dir: Path,
) -> None:
    # M1-15: what the system prompt says Jarvis can do. The stdio plugin is not loaded.
    tools = registry(with_garden(plugin_dir))
    assert tools.capabilities(None, "fr") == ["arroser le jardin", "gérer la cuisine"]
    assert tools.capabilities(None, "en") == ["water the garden", "run the kitchen"]
    assert tools.capabilities(None, "nl") == ["water the garden", "run the kitchen"]  # English


def test_a_plugin_whose_tools_are_all_denied_is_not_a_capability(plugin_dir: Path) -> None:
    tools = registry(with_garden(plugin_dir), roles={"visitor": "guest"})
    # A guest may not send messages: the garden goes, the kitchen keeps its timer.
    assert tools.capabilities("visitor", "fr") == ["gérer la cuisine"]


def test_a_plugin_left_out_is_neither_offered_nor_a_capability(plugin_dir: Path) -> None:
    tools = ToolRegistry.load(services(), directory=plugin_dir, without={"kitchen"})
    assert tools.specs(None) == [] and tools.capabilities(None, "fr") == []
    with pytest.raises(ManifestError, match="greenhouse"):
        ToolRegistry.load(services(), directory=plugin_dir, without={"greenhouse"})


def test_capabilities_are_only_those_of_the_tools_offered(
    plugin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Review of M1-15: beyond MAX_TOOLS the model is not offered the last tools; their
    # plugins must not be named either, until selection by similarity (M2).
    tools = "".join(
        f"  - name: big.tool_{letter}\n    description: x\n    category: info\n"
        "    side_effect: none\n"
        "    parameters: {type: object, properties: {q: {type: string}}, required: [q]}\n"
        for letter in "abcdefgh"
    )
    big = (
        "id: big\nversion: 0.1.0\nscope: household\ntransport: in-process\n"
        "entry: tests.services.tool_hub.plugins:create_big\n"
        "capability: {fr: faire beaucoup, en: do a lot}\ntools:\n" + tools
    )
    (plugin_dir / "big").mkdir()
    (plugin_dir / "big" / "manifest.yaml").write_text(big, encoding="utf-8")
    caplog.set_level(logging.WARNING)
    registry_ = registry(plugin_dir)
    assert len(registry_.specs(None)) == MAX_TOOLS
    assert registry_.capabilities(None, "fr") == ["faire beaucoup"]
    assert any("more than 8 tools" in record.getMessage() for record in caplog.records)


def test_the_model_only_sees_tools_allowed_for_the_profile(plugin_dir: Path) -> None:
    tools = registry(plugin_dir, roles={"visitor": "guest"})
    assert "kitchen_secret" not in [spec.name for spec in tools.specs("visitor")]


def test_at_most_eight_tools_are_offered() -> None:
    assert MAX_TOOLS == 8


async def test_an_allowed_call_runs_and_returns_the_envelope(plugin_dir: Path) -> None:
    tools = registry(plugin_dir)
    tool, outcome = await tools.run(
        request(label="pâtes"), conversation_id="conv_1", profile_id=None, lang="fr"
    )
    assert tool is not None and tool.name == "kitchen.timer"
    assert outcome.status is ToolStatus.DONE and outcome.summary == "timer pâtes started"
    ((name, arguments, context),) = plugins.CALLS
    assert (name, arguments, context.lang, context.conversation_id) == (
        "kitchen.timer",
        {"label": "pâtes"},
        "fr",
        "conv_1",
    )
    result = outcome.result(call_id=context.call_id, source="kitchen", lang="fr")
    assert result.untrusted and result.status is ToolStatus.DONE  # the normalised envelope


async def test_execution_needs_the_allowed_decision_of_that_very_call(plugin_dir: Path) -> None:
    tools = registry(plugin_dir)
    call, decision = tools.submit(
        request(label="x"), conversation_id="conv_1", profile_id=None, lang="fr"
    )
    assert decision.decision is Decision.ALLOWED

    other = ActionDecision(call_id="call_other", decision=Decision.ALLOWED, reason="", lang="fr")
    denied = ActionDecision(call_id=call.id, decision=Decision.DENIED, reason="", lang="fr")
    for wrong in (other, denied):
        outcome = await tools.execute(call, wrong, lang="fr")
        assert outcome.status is ToolStatus.FAILED
    assert plugins.CALLS == []  # never executed

    assert (await tools.execute(call, decision, lang="fr")).status is ToolStatus.DONE


async def test_the_decision_is_checked_again_at_execution(plugin_dir: Path) -> None:
    roles: dict[str, str] = {}
    tools = registry(plugin_dir, roles=roles)
    call, decision = tools.submit(
        request("kitchen_secret"), conversation_id="conv_1", profile_id="ben", lang="fr"
    )
    assert decision.decision is Decision.ALLOWED
    roles["ben"] = "guest"  # permissions changed between the decision and the execution
    assert (await tools.execute(call, decision, lang="fr")).status is ToolStatus.FAILED


async def test_a_denied_call_is_not_run_and_says_so(plugin_dir: Path) -> None:
    tools = registry(plugin_dir, roles={"visitor": "guest"})
    _, outcome = await tools.run(
        request("kitchen_secret"), conversation_id="conv_1", profile_id="visitor", lang="fr"
    )
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je n'ai pas le droit de faire ça."


@pytest.mark.parametrize(
    "bad",
    [
        ToolCallRequest(id="c1", name="kitchen_timer", invalid_arguments="{label: oops"),
        ToolCallRequest(id="c1", name="kitchen_timer", arguments={"colour": "blue"}),
        ToolCallRequest(id="c1", name="kitchen_teleport"),
    ],
)
async def test_bad_calls_fail_without_running(plugin_dir: Path, bad: ToolCallRequest) -> None:
    tools = registry(plugin_dir)
    _, outcome = await tools.run(bad, conversation_id="conv_1", profile_id=None, lang="fr")
    assert outcome.status is ToolStatus.FAILED
    assert plugins.CALLS == []


async def test_a_crashing_tool_fails_and_its_arguments_are_not_logged(
    plugin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    tools = registry(plugin_dir)
    _, outcome = await tools.run(
        request("kitchen_broken", secret="my diary"),
        conversation_id="conv_1",
        profile_id=None,
        lang="fr",
    )
    assert outcome.status is ToolStatus.FAILED
    logged = " ".join(record.getMessage() + str(record.__dict__) for record in caplog.records)
    assert "kitchen.broken" in logged and "my diary" not in logged


def test_a_manifest_tool_without_a_handler_is_an_error(plugin_dir: Path) -> None:
    text = MANIFEST + (
        "  - name: kitchen.ghost\n    description: x\n    category: info\n"
        "    side_effect: none\n"
        "    parameters: {type: object, properties: {q: {type: string}}, required: [q]}\n"
    )
    (plugin_dir / "kitchen" / "manifest.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ManifestError, match=r"kitchen\.ghost"):
        registry(plugin_dir)


async def no_ring(timer: Timer) -> None:
    pass


async def test_some_tools_are_offered_only_when_the_request_asks_for_them() -> None:
    # P-06: the model stored "Mon frère arrive demain soir." 5 times out of 5 although
    # the prompt said never to remember on its own initiative.
    timers = Timers(no_ring, ring_interval_s=10, ring_timeout_s=300)
    config = JarvisConfig(llm=LLMSettings(model="m"))
    memory = FactStore(":memory:")
    tools = ToolRegistry.load(PluginServices(config=config, timers=timers, memory=memory))

    def offered(request: str) -> list[str]:
        return [spec.name for spec in tools.specs(None, request, "fr")]

    assert "memory_remember" in offered("Souviens-toi que mon frère s'appelle Antoine.")
    assert "memory_remember" not in offered("Mon frère arrive demain soir.")
    assert "memory_forget" not in offered("Mon frère arrive demain soir.")
    assert "memory_forget" in offered("Oublie que la voisine s'appelle Claire.")
    assert "time_now" in offered("Mon frère arrive demain soir.")  # the others always are
    assert "memory_remember" in [spec.name for spec in tools.specs(None)]  # no request: all
    await timers.close()
