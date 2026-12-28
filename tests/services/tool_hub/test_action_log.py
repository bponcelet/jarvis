"""Every decision and every execution goes to the action log, whatever the path (M3-05)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from sqlalchemy import select

from jarvis.services.household import schema
from jarvis.services.household.store import Household
from jarvis.services.memory.store import FactStore
from jarvis.services.policy.policy import DEFAULT_PERMISSIONS, KEYBOARD, Policy
from jarvis.services.tool_hub.audit import UNKNOWN_TOOL, ActionLogError, logged_arguments
from jarvis.services.tool_hub.manifest import PluginManifest, ToolManifest
from jarvis.services.tool_hub.plugin import PluginServices, ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ActionDecision, Decision, ToolCall, ToolStatus
from jarvis.shared.i18n import t

from . import plugins
from .test_registry import FAST, MANIFEST, request, ring_of, services


class Recorder:
    """The action log, in memory; `failing` makes every write fail, `fail` some."""

    def __init__(self, *, failing: bool = False, fail: frozenset[str] = frozenset()) -> None:
        self.lines: list[dict[str, Any]] = []
        self.failing = failing
        self.fail = fail

    def decided(self, **line: Any) -> str:
        self._check("decided")
        self.lines.append({"kind": "decided", **line})
        return str(len(self.lines) - 1)

    def started(self, **line: Any) -> str:
        self._check("started")
        self.lines.append({"kind": "started", "status": "running", **line})
        return str(len(self.lines) - 1)

    def finished(self, line_id: str, **result: Any) -> None:
        self._check("finished")
        self.lines[int(line_id)].update(result)

    def _check(self, what: str) -> None:
        if self.failing or what in self.fail:
            raise ActionLogError("the action log could not write (OperationalError)")


@pytest.fixture
def plugin_dir(tmp_path: Path) -> Path:
    (tmp_path / "kitchen").mkdir()
    (tmp_path / "kitchen" / "manifest.yaml").write_text(MANIFEST, encoding="utf-8")
    return tmp_path


def logged(plugin_dir: Path, recorder: Recorder, **policy: Any) -> ToolRegistry:
    plugins.CALLS.clear()
    return ToolRegistry.load(
        services(), directory=plugin_dir, policy=Policy(**policy), action_log=recorder
    )


async def run(tools: ToolRegistry, call: ToolCallRequest, profile_id: str | None = None) -> Any:
    _, outcome = await tools.run(
        call, conversation_id="c", profile_id=profile_id, lang="fr", role=None
    )
    return outcome


async def test_an_allowed_call_writes_its_decision_then_its_execution(plugin_dir: Path) -> None:
    recorder = Recorder()
    outcome = await run(logged(plugin_dir, recorder), request(label="pâtes"), "prf_one")
    assert outcome.status is ToolStatus.DONE
    decided, executed = recorder.lines
    assert decided["kind"] == "decided" and decided["decision"] == "allowed"
    assert decided["tool"] == "kitchen.timer" and decided["arguments"] == {"label": "pâtes"}
    assert executed["kind"] == "started" and executed["profile_id"] == "prf_one"
    assert (executed["status"], executed["summary"]) == ("done", "timer pâtes started")


async def test_a_denied_or_held_call_writes_its_decision_only(plugin_dir: Path) -> None:
    held = {**DEFAULT_PERMISSIONS, "timers": {"parent": Decision.NEEDS_APPROVAL}}
    for call, profile_id, permissions, expected in (
        (request("kitchen_secret", to="x"), "prf_unknown", DEFAULT_PERMISSIONS, "denied"),
        (request(label="x"), None, held, "needs_approval"),
    ):
        recorder = Recorder()
        tools = logged(plugin_dir, recorder, permissions=permissions)
        outcome = await run(tools, call, profile_id)  # a guest; a parent
        assert outcome.status is ToolStatus.FAILED and plugins.CALLS == []
        (line,) = recorder.lines
        assert (line["kind"], line["decision"], line["profile_id"]) == (
            "decided",
            expected,
            profile_id,
        )


async def test_a_call_refused_at_execution_is_logged_failed(plugin_dir: Path) -> None:
    recorder = Recorder()
    tools = logged(plugin_dir, recorder)
    call, _ = tools.submit(
        request(label="x"), conversation_id="c", profile_id=None, lang="fr", role=None
    )
    other = ActionDecision(call_id="another", decision=Decision.ALLOWED, reason="r", lang="fr")
    outcome = await tools.execute(call, other, lang="fr")
    assert outcome.status is ToolStatus.FAILED and plugins.CALLS == []
    refused = recorder.lines[-1]
    assert (refused["decision"], refused["status"], refused["summary"]) == (
        "denied",
        "failed",
        "not allowed",
    )


async def test_a_crashing_tool_is_logged_failed(plugin_dir: Path) -> None:
    recorder = Recorder()
    await run(logged(plugin_dir, recorder), request("kitchen_broken", secret="s"))
    assert recorder.lines[-1]["status"] == "failed"
    assert recorder.lines[-1]["summary"] == "RuntimeError"


async def test_a_long_text_is_cut_in_the_log_only(plugin_dir: Path) -> None:
    recorder = Recorder()
    await run(logged(plugin_dir, recorder), request(label="é" * 500))
    assert len(recorder.lines[0]["arguments"]["label"]) == 200
    assert plugins.CALLS[0][1]["label"] == "é" * 500


async def test_an_unwritable_log_stops_the_call_before_it_runs(plugin_dir: Path) -> None:
    outcome = await run(logged(plugin_dir, Recorder(failing=True)), request(label="x"))
    assert outcome.status is ToolStatus.FAILED and plugins.CALLS == []
    assert "action log unavailable" in outcome.summary
    # Not `policy`'s refusal: no "qui me parle ?" for it, and Jarvis says it failed.
    assert not outcome.denied and outcome.speech == t("tool.failed", "fr")


async def test_a_held_call_whose_line_fails_is_not_a_denial(plugin_dir: Path) -> None:
    held = {**DEFAULT_PERMISSIONS, "timers": {"parent": Decision.NEEDS_APPROVAL}}
    tools = logged(plugin_dir, Recorder(failing=True), permissions=held)
    outcome = await run(tools, request(label="x"))
    assert outcome.status is ToolStatus.FAILED and not outcome.denied
    assert outcome.summary == "action log unavailable"


async def test_a_decision_logged_but_an_execution_not_is_not_run(plugin_dir: Path) -> None:
    recorder = Recorder(fail=frozenset({"started"}))
    outcome = await run(logged(plugin_dir, recorder), request(label="x"))
    assert outcome.status is ToolStatus.FAILED and plugins.CALLS == []
    assert [line["kind"] for line in recorder.lines] == ["decided"]


async def test_a_result_that_cannot_be_logged_is_still_returned(plugin_dir: Path) -> None:
    recorder = Recorder(fail=frozenset({"finished"}))
    outcome = await run(logged(plugin_dir, recorder), request(label="x"))
    assert outcome.status is ToolStatus.DONE and len(plugins.CALLS) == 1
    assert recorder.lines[-1]["status"] == "running"  # `interrupted` at the next start


async def test_a_call_cancelled_while_it_runs_is_interrupted_at_once(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def slow(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    manifest = PluginManifest.model_validate(yaml.safe_load(MANIFEST))
    handlers = {"kitchen.timer": slow, "kitchen.broken": slow, "kitchen.secret": slow}
    recorder = Recorder()
    tools = ToolRegistry(Policy(), [(manifest, handlers)], action_log=recorder)
    task = asyncio.ensure_future(run(tools, request(label="x")))  # a barge-in comes
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    executed = recorder.lines[-1]
    assert (executed["status"], executed["summary"]) == (
        "interrupted",
        "cancelled: its effect is unknown",
    )


async def test_attempts_that_never_reach_policy_are_logged_denied(plugin_dir: Path) -> None:
    recorder = Recorder()
    tools = logged(plugin_dir, recorder)
    await run(tools, ToolCallRequest(id="c1", name="kitchen_nothing", arguments={"a": "b"}))
    invalid = ToolCallRequest(id="c2", name="kitchen_timer", invalid_arguments="{oops")
    await run(tools, invalid)
    assert [(line["tool"], line["decision"], line["arguments"]) for line in recorder.lines] == [
        ("kitchen_nothing", "denied", {}),
        ("kitchen.timer", "denied", {}),
    ]
    assert plugins.CALLS == []


def test_memory_lines_keep_the_fact_s_id_never_its_text() -> None:
    tool = ToolManifest.model_validate(
        {"name": "memory.forget", "description": "x", "category": "memory",
         "side_effect": "irreversible",
         "parameters": {"type": "object", "properties": {"fact": {"type": "string"}},
                        "required": ["fact"]}}
    )  # fmt: skip
    assert logged_arguments(tool, {"fact": "la voisine"}) == {}
    data = {"fact_id": "fct_1", "text": "la voisine"}
    assert logged_arguments(tool, {"fact": "la voisine"}, data) == {"fact_id": "fct_1"}


async def test_a_fact_remembered_then_forgotten_leaves_no_text_in_the_log() -> None:
    home, _ = Household.open("sqlite:///:memory:")
    config = JarvisConfig(llm=LLMSettings(model="m"))
    memory = FactStore(":memory:")
    tools = ToolRegistry.load(
        PluginServices(config=config, memory=memory),
        without=("weather", "web_search", "time_and_timers", "reminders", "lists"),
        in_process=True,
        action_log=home.action_log(),
    )
    try:
        fact = "la voisine s'appelle Claire"
        remember = ToolCallRequest(id="c1", name="memory_remember", arguments={"fact": fact})
        assert (await run(tools, remember)).status is ToolStatus.DONE
        forget = ToolCallRequest(id="c2", name="memory_forget", arguments={"fact": fact})
        assert (await run(tools, forget)).status is ToolStatus.DONE
    finally:
        await tools.aclose()
    with home.engine.connect() as connection:
        rows = [dict(row) for row in connection.execute(select(schema.action_log)).mappings()]
    assert len(rows) == 4 and "Claire" not in json.dumps(rows, ensure_ascii=False)
    executed = [row for row in rows if row["status"] == "done"]
    ids = [json.loads(row["arguments"]) for row in executed]
    assert ids[0] == ids[1] and ids[0]["fact_id"].startswith("fact_")
    memory.close()
    home.close()


async def test_an_export_is_decided_and_logged_as_the_keyboard(plugin_dir: Path) -> None:
    home, _ = Household.open("sqlite:///:memory:")
    config = JarvisConfig(llm=LLMSettings(model="m"))
    tools = ToolRegistry.load(
        PluginServices(config=config, memory=FactStore(":memory:")),
        without=("weather", "web_search", "time_and_timers", "reminders"),
        in_process=True,
        action_log=home.action_log(),
    )
    try:
        outcome = await tools.export("lists", "prf_one", lang="fr")
    finally:
        await tools.aclose()
    assert outcome is not None and outcome.status is ToolStatus.DONE
    lines = home.action_log().lines()
    assert {line.profile_id for line in lines} == {KEYBOARD}
    assert [line.status for line in lines] == ["decided", "done"]
    home.close()


@pytest.mark.parametrize("failing", [False, True])
async def test_stop_is_logged_and_runs_even_when_the_log_cannot_be_written(failing: bool) -> None:
    recorder = Recorder()
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST)
    tools = ToolRegistry.load(
        PluginServices(config=config),
        without=("memory", "weather", "web_search"),
        in_process=True,
        action_log=recorder,
    )
    try:
        ((plugin_id, ring), *_) = await ring_of(tools)
        recorder.failing = failing
        outcome = await tools.stop(
            plugin_id, [ring.ring_id], conversation_id="c", profile_id=None, lang="fr", role=None
        )
        assert outcome is not None and outcome.status is ToolStatus.DONE
    finally:
        await tools.aclose()
    stops = [line for line in recorder.lines if line["tool"] == "timer.stop"]
    assert [line["kind"] for line in stops] == ([] if failing else ["decided", "started"])


async def test_the_model_calling_a_hidden_tool_is_logged_denied() -> None:
    recorder = Recorder()
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST)
    tools = ToolRegistry.load(
        PluginServices(config=config),
        without=("memory", "weather", "web_search"),
        in_process=True,
        action_log=recorder,
    )
    try:
        stop = ToolCallRequest(id="c1", name="timer_stop", arguments={"ring_ids": ["r"]})
        outcome = await run(tools, stop)
    finally:
        await tools.aclose()
    assert outcome.status is ToolStatus.FAILED
    assert [(line["tool"], line["decision"]) for line in recorder.lines] == [
        ("timer.stop", "denied")
    ]


def erasing(recorder: Recorder, **policy: Any) -> ToolRegistry:
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST)
    return ToolRegistry.load(
        PluginServices(config=config),
        without=("memory", "weather", "web_search"),
        in_process=True,
        action_log=recorder,
        policy=Policy(**policy),
    )


async def test_each_plugin_s_erase_tool_is_known() -> None:
    tools = erasing(Recorder())
    try:
        assert tools.erase_tools() == {
            "lists": "list_erase",
            "reminders": "reminder_erase",
            "time_and_timers": "timer_erase",
        }
    finally:
        await tools.aclose()


async def test_an_erasure_runs_on_the_keyboard_s_yes_and_both_decisions_are_logged() -> None:
    # M3-06: `jarvis profile erase` asked "y/N" first; that yes is the confirmation grant.
    recorder = Recorder()
    tools = erasing(recorder)
    try:
        outcome = await tools.erase("lists", "prf_one", lang="fr", yes_from=KEYBOARD)
    finally:
        await tools.aclose()
    assert outcome is not None and outcome.status is ToolStatus.DONE
    assert outcome.data == {"erased": 0}
    decided = [line for line in recorder.lines if line["kind"] == "decided"]
    assert [line["decision"] for line in decided] == ["needs_confirmation", "allowed"]
    assert decided[1]["reason"].endswith(f"; yes from {KEYBOARD}")
    assert {line["profile_id"] for line in recorder.lines} == {KEYBOARD}
    assert recorder.lines[-1]["kind"] == "started" and recorder.lines[-1]["status"] == "done"


@pytest.mark.parametrize("fail", [frozenset({"decided"}), frozenset({"started"})])
async def test_an_erasure_does_not_run_without_its_log_line(fail: frozenset[str]) -> None:
    # Review of M3-06 PR 1: stop and export run without the log; an irreversible erasure
    # does not, and the command can be run again once the log works.
    recorder = Recorder()
    tools = erasing(recorder, roles={"prf_one": "adult"})
    try:
        _, done = await tools.run(
            ToolCallRequest(
                id="c1", name="list_add", arguments={"list": "courses", "item": "lait"}
            ),
            conversation_id="c",
            profile_id="prf_one",
            lang="fr",
            role="adult",
        )
        assert done.status is ToolStatus.DONE
        recorder.lines.clear()
        recorder.fail = fail  # from the erasure on
        outcome = await tools.erase("lists", "prf_one", lang="fr", yes_from=KEYBOARD)
        recorder.fail = frozenset()
        lines = list(recorder.lines)  # the erasure's, not the export's below
        exported = await tools.export("lists", "prf_one", lang="fr")
    finally:
        await tools.aclose()
    assert exported is not None
    added = [item for items in exported.data.values() for item in _items(items)]
    assert outcome is not None and outcome.status is ToolStatus.FAILED
    assert not any(line["kind"] == "started" for line in lines)
    assert "lait" in added  # nothing erased: the person's item is still there


async def test_a_plugin_without_an_erase_tool_has_no_erasure() -> None:
    tools = erasing(Recorder())
    try:
        assert await tools.erase("weather", "prf_one", lang="fr", yes_from=KEYBOARD) is None
    finally:
        await tools.aclose()


@pytest.mark.parametrize(
    ("plugin_id", "tool", "arguments"),
    [
        ("lists", "list_add", {"list": "courses", "item": "lait"}),
        ("time_and_timers", "timer_start", {"label": "riz", "minutes": 5}),
        ("reminders", "reminder_set", {"text": "appeler le garage", "minutes": 60}),
    ],
)
async def test_each_plugin_erases_what_the_person_added_on_the_keyboard_s_yes(
    plugin_id: str, tool: str, arguments: dict[str, Any]
) -> None:
    # The ticket's "a test per plugin": data added by a member, erased through `policy`.
    tools = erasing(Recorder(), roles={"prf_one": "adult"})
    try:
        _, added = await tools.run(
            ToolCallRequest(id="c1", name=tool, arguments=arguments),
            conversation_id="c",
            profile_id="prf_one",
            lang="fr",
            role="adult",
        )
        assert added.status is ToolStatus.DONE
        outcome = await tools.erase(plugin_id, "prf_one", lang="fr", yes_from=KEYBOARD)
        assert outcome is not None and outcome.data == {"erased": 1}
        exported = await tools.export(plugin_id, "prf_one", lang="fr")
        assert exported is not None and not any(exported.data.values())
    finally:
        await tools.aclose()


def _items(value: Any) -> list[str]:
    """The item texts in a list export, whatever its nesting."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for v in value.values() for text in _items(v)]
    if isinstance(value, list):
        return [text for v in value for text in _items(v)]
    return []


async def test_an_erasure_names_who_said_yes() -> None:
    # Review of M3-06 PR 3b: the caller must say whose yes it is; there is no default.
    tools = erasing(Recorder())
    try:
        with pytest.raises(TypeError, match="yes_from"):
            await tools.erase("lists", "prf_one", lang="fr")  # type: ignore[call-arg]
    finally:
        await tools.aclose()


async def test_a_call_to_execute_for_a_tool_not_loaded_is_logged_denied(plugin_dir: Path) -> None:
    recorder = Recorder()
    tools = logged(plugin_dir, recorder)
    call = ToolCall(
        conversation_id="c",
        profile_id="prf_one",
        tool="kitchen.nothing",
        arguments={"a": "b"},
        lang="fr",
    )
    allowed = ActionDecision(call_id=call.id, decision=Decision.ALLOWED, reason="", lang="fr")
    assert (await tools.execute(call, allowed, lang="fr")).status is ToolStatus.FAILED
    assert [
        (line["kind"], line["tool"], line["decision"], line["arguments"], line["reason"])
        for line in recorder.lines
    ] == [("decided", "kitchen.nothing", "denied", {}, UNKNOWN_TOOL)]
    assert recorder.lines[0]["profile_id"] == "prf_one"
