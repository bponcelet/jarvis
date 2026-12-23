"""Every decision and every execution goes to the action log, whatever the path (M3-05)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from jarvis.services.household import schema
from jarvis.services.household.store import Household
from jarvis.services.memory.store import FactStore
from jarvis.services.policy.policy import DEFAULT_PERMISSIONS, KEYBOARD, Policy
from jarvis.services.tool_hub.audit import ActionLogError, logged_arguments
from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ActionDecision, Decision, ToolStatus

from . import plugins
from .test_registry import FAST, MANIFEST, request, ring_of, services


class Recorder:
    """The action log, in memory; `failing` makes every write fail."""

    def __init__(self, *, failing: bool = False) -> None:
        self.lines: list[dict[str, Any]] = []
        self.failing = failing

    def decided(self, **line: Any) -> None:
        self._check()
        self.lines.append({"kind": "decided", **line})

    def started(self, **line: Any) -> str:
        self._check()
        self.lines.append({"kind": "started", "status": "running", **line})
        return str(len(self.lines) - 1)

    def finished(self, line_id: str, **result: Any) -> None:
        self._check()
        self.lines[int(line_id)].update(result)

    def _check(self) -> None:
        if self.failing:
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
