"""Plugins as MCP servers over stdio (ADR 0018; ticket M2-02).

These tests start real processes (`mcp_probe.py`), with no network: about a second each.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.client.subscriptions import ListenNotSupportedError
from mcp_types import CONNECTION_CLOSED, REQUEST_TIMEOUT

from jarvis.evals.tools import fixed_world
from jarvis.evals.world import EvalPlugins, WorldServer
from jarvis.services.memory.store import FactStore
from jarvis.services.policy.policy import Policy
from jarvis.services.scheduler.timers import Timer, TimerStore
from jarvis.services.tool_hub.manifest import PLUGINS_DIR, load_manifest, load_manifests
from jarvis.services.tool_hub.plugin import PluginEvent, PluginServices, ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.tool_hub.serve import CONFIG_ENV, DATA_ONLY_ENV, plugin_config
from jarvis.services.tool_hub.stdio import (
    PluginHost,
    call_meta,
    error_outcome,
    is_repository_plugin,
    outcome_from,
    plugin_environment,
)
from jarvis.shared.config import (
    CHILD_BLOCKED,
    JarvisConfig,
    LLMSettings,
    MemorySettings,
    TimerSettings,
    ToolSettings,
)
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ActionDecision, Decision, ToolCall, ToolStatus
from jarvis.shared.i18n import t

from .mcp_probe import STDERR_MARK

PROBE = Path(__file__).with_name("mcp_probe.py")


def tool(name: str, extra: str = "") -> str:
    return f"""
  - name: probe.{name}
    description: Probe {name}.
    category: info
    side_effect: none{extra}
    parameters: {{type: object, properties: {{q: {{type: string}}}}, required: [q]}}"""


def manifest_text(
    server: Path,
    *names: str,
    events: bool = False,
    command: str | None = None,
    safe_search: bool = False,
) -> str:
    tools = "".join(tool(name, "\n    timeout_s: 0.5" if name == "sleep" else "") for name in names)
    return f"""
id: probe
version: 0.1.0
scope: household
transport: stdio
command: {command or f"[python, {json.dumps(str(PROBE))}, {json.dumps(str(server))}]"}
config: [household.timezone]
events: {"true" if events else "false"}
safe_search: {"true" if safe_search else "false"}
capability: {{fr: sonder, en: probe}}
tools:{tools}
"""


ALL = ("meta", "environment", "sleep", "crash", "noisy", "ring", "extra")
DECLARED = ALL[:-1]  # the server also lists probe.extra, which the manifest does not declare


@pytest.fixture
def plugins(tmp_path: Path) -> Path:
    """`plugins/probe/manifest.yaml` for Jarvis, and the server's own fuller manifest."""
    server = tmp_path / "server.yaml"
    server.write_text(manifest_text(server, *ALL, events=True), encoding="utf-8")
    folder = tmp_path / "plugins" / "probe"
    folder.mkdir(parents=True)
    (folder / "manifest.yaml").write_text(
        manifest_text(server, *DECLARED, events=True), encoding="utf-8"
    )
    return tmp_path / "plugins"


def config(tmp_path: Path) -> JarvisConfig:
    return JarvisConfig(
        llm=LLMSettings(model="m"),
        memory=MemorySettings(db_path=str(tmp_path / "secret-memory.sqlite3")),
        tools=ToolSettings(plugin_data_dir=str(tmp_path / "data")),
    )


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def load(plugins: Path, host: PluginHost, tmp_path: Path) -> ToolRegistry:
    services = PluginServices(config=config(tmp_path))
    return ToolRegistry.load(
        services, directory=plugins, host=host, policy=Policy(roles={"p_1": "parent"})
    )


async def close(tools: ToolRegistry) -> None:
    """The tests pass their own host: the registry leaves it to them."""
    assert tools.host is not None
    await tools.host.aclose()


def host_for(tmp_path: Path, **options: Any) -> PluginHost:
    options.setdefault("trusted", lambda manifest: True)  # stands for a repository plugin
    return PluginHost(config(tmp_path), **options)


async def run(tools: ToolRegistry, name: str, q: str = "x", **arguments: Any) -> Any:
    request = ToolCallRequest(id="c1", name=f"probe_{name}", arguments={"q": q, **arguments})
    return (
        await tools.run(request, conversation_id="c_1", profile_id="p_1", lang="en", role=None)
    )[1]


async def test_tools_are_listed_and_an_undeclared_one_is_refused(
    plugins: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    host = host_for(tmp_path)
    tools = load(plugins, host, tmp_path)
    try:
        await tools.start()
        assert host.plugins["probe"].running
        assert "probe_extra" not in [spec.name for spec in tools.specs(None)]
        outcome = await run(tools, "extra")
        assert outcome.status is ToolStatus.FAILED and "unknown tool" in outcome.summary
        assert any("does not declare" in r.getMessage() for r in caplog.records)
    finally:
        await close(tools)


async def test_a_call_carries_the_person_the_language_and_the_conversation(
    plugins: Path, tmp_path: Path
) -> None:
    host = host_for(tmp_path)
    tools = load(plugins, host, tmp_path)
    try:
        outcome = await run(tools, "meta")
        assert outcome.status is ToolStatus.DONE
        assert outcome.data == {
            "profile_id": "p_1",
            "lang": "en",
            "device_id": None,
            "conversation_id": "c_1",
            "safe_search": None,  # a parent's call: no filter asked
        }
        assert outcome.speech == "Fait."  # a repository plugin may speak
    finally:
        await close(tools)


@pytest.mark.parametrize("asks", [True, False])
async def test_a_child_s_call_asks_for_strict_safe_search_only_where_the_manifest_asks(
    plugins: Path, tmp_path: Path, asks: bool
) -> None:
    # M3-09: `jarvis/safe_search: strict` for a plugin whose manifest asks for it; any
    # other plugin never learns which calls are a child's (review of PR 2).
    server = tmp_path / "server.yaml"
    (plugins / "probe" / "manifest.yaml").write_text(
        manifest_text(server, *DECLARED, events=True, safe_search=asks), encoding="utf-8"
    )
    host = host_for(tmp_path)
    services = PluginServices(config=config(tmp_path))
    tools = ToolRegistry.load(
        services, directory=plugins, host=host, policy=Policy(roles={"p_kid": "child"})
    )
    try:
        request = ToolCallRequest(id="c1", name="probe_meta", arguments={"q": "x"})
        _, outcome = await tools.run(
            request, conversation_id="c_1", profile_id="p_kid", lang="fr", role=None
        )
        assert outcome.data["safe_search"] == ("strict" if asks else None)
    finally:
        await close(tools)


async def test_a_plugin_from_elsewhere_never_learns_a_call_is_a_child_s(
    plugins: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # M3-09 review: as speech and events, the child's filter is for repository plugins.
    caplog.set_level(logging.WARNING)
    server = tmp_path / "server.yaml"
    (plugins / "probe" / "manifest.yaml").write_text(
        manifest_text(server, *DECLARED, events=True, safe_search=True), encoding="utf-8"
    )
    host = host_for(tmp_path, trusted=lambda manifest: False)
    services = PluginServices(config=config(tmp_path))
    tools = ToolRegistry.load(
        services, directory=plugins, host=host, policy=Policy(roles={"p_kid": "child"})
    )
    try:
        request = ToolCallRequest(id="c1", name="probe_meta", arguments={"q": "x"})
        _, outcome = await tools.run(
            request, conversation_id="c_1", profile_id="p_kid", lang="fr", role=None
        )
        assert outcome.data["safe_search"] is None
        assert "plugin probe asks for safe_search: ignored" in caplog.text
    finally:
        await close(tools)


def test_a_call_s_meta_holds_jarvis_s_keys_and_never_the_role() -> None:
    child = ToolContext("c1", "c_1", "p_kid", "fr", safe_search="strict")
    assert call_meta(child, safe_search=True) == {
        "jarvis/profile_id": "p_kid",
        "jarvis/lang": "fr",
        "jarvis/conversation_id": "c_1",
        "jarvis/safe_search": "strict",
    }
    assert "jarvis/safe_search" not in call_meta(child, safe_search=False)
    assert set(call_meta(ToolContext("c1", "c_1", None, "en"), safe_search=True)) == {
        "jarvis/lang",
        "jarvis/conversation_id",
    }


async def test_speech_from_another_plugin_is_ignored(plugins: Path, tmp_path: Path) -> None:
    host = host_for(tmp_path, trusted=is_repository_plugin)  # a script: not a repository one
    tools = load(plugins, host, tmp_path)
    try:
        outcome = await run(tools, "meta")
        assert outcome.status is ToolStatus.DONE and outcome.speech is None
    finally:
        await close(tools)


async def test_a_slow_call_fails_and_the_plugin_still_answers(
    plugins: Path, tmp_path: Path
) -> None:
    tools = load(plugins, host_for(tmp_path), tmp_path)
    try:
        started = time.perf_counter()
        outcome = await run(tools, "sleep", seconds=5)
        assert outcome.status is ToolStatus.FAILED and "0.5 s" in outcome.summary
        assert time.perf_counter() - started < 3
        assert (await run(tools, "meta")).status is ToolStatus.DONE
    finally:
        await close(tools)


async def test_a_crashed_plugin_fails_then_restarts_after_a_minute(
    plugins: Path, tmp_path: Path
) -> None:
    clock = Clock()
    tools = load(plugins, host_for(tmp_path, clock=clock), tmp_path)
    try:
        assert (await run(tools, "meta")).status is ToolStatus.DONE
        crashed = await run(tools, "crash")
        assert crashed.status is ToolStatus.FAILED
        clock.now += 30
        waiting = await run(tools, "meta")
        assert waiting.status is ToolStatus.FAILED and "not running" in waiting.summary
        clock.now += 31
        assert (await run(tools, "meta")).status is ToolStatus.DONE
    finally:
        await close(tools)


async def test_a_plugin_that_rings_is_restarted_without_waiting_for_a_call(
    plugins: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its timers must ring after a crash while idle (M2-03), within the restart window.
    monkeypatch.setattr("jarvis.services.tool_hub.stdio.REVIVE_POLL_S", 0.05)
    clock = Clock()
    tools = load(plugins, host_for(tmp_path, clock=clock), tmp_path)
    assert tools.host is not None
    plugin = tools.host.plugins["probe"]
    try:
        assert (await run(tools, "meta")).status is ToolStatus.DONE
        assert (await run(tools, "crash")).status is ToolStatus.FAILED
        await asyncio.sleep(0.3)
        assert not plugin.running  # not before the window
        clock.now += 61
        for _ in range(200):
            if plugin.running:
                break
            await asyncio.sleep(0.05)
        assert plugin.running  # no call made it start
    finally:
        await close(tools)


async def test_policy_is_checked_again_at_execution(plugins: Path, tmp_path: Path) -> None:
    host = host_for(tmp_path)
    tools = load(plugins, host, tmp_path)
    call = ToolCall(
        conversation_id="c_1", profile_id="p_1", tool="probe.meta", arguments={}, lang="fr"
    )
    other = ToolCall(
        conversation_id="c_1", profile_id="p_1", tool="probe.meta", arguments={}, lang="fr"
    )
    decision = ActionDecision(
        call_id=other.id, decision=Decision.ALLOWED, reason="another call", lang="fr"
    )
    outcome = await tools.execute(call, decision, lang="fr")
    assert outcome.status is ToolStatus.FAILED and outcome.summary == "not allowed"
    assert not host.plugins["probe"].running  # the plugin was not even started
    await close(tools)


async def test_stderr_stays_in_the_plugins_file_not_in_the_logs(
    plugins: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    tools = load(plugins, host_for(tmp_path), tmp_path)
    try:
        assert (await run(tools, "noisy", q="Brussels")).status is ToolStatus.DONE
    finally:
        await close(tools)
    assert not any(STDERR_MARK in record.getMessage() for record in caplog.records)
    assert STDERR_MARK in (tmp_path / "data" / "probe" / "stderr.log").read_text("utf-8")


async def test_an_event_reaches_jarvis_and_is_said_from_the_locales(
    plugins: Path, tmp_path: Path
) -> None:
    received: list[tuple[str, PluginEvent]] = []
    arrived = asyncio.Event()

    async def on_event(plugin_id: str, event: PluginEvent) -> None:
        received.append((plugin_id, event))
        arrived.set()

    tools = load(plugins, host_for(tmp_path, on_event=on_event), tmp_path)
    try:
        request = ToolCallRequest(id="c1", name="probe_ring", arguments={"q": "ring_1"})
        await tools.run(request, conversation_id="c_1", profile_id=None, lang="fr", role=None)
        await asyncio.wait_for(arrived.wait(), 10)
        await asyncio.sleep(0.6)  # the second, identical publication
    finally:
        await close(tools)
    assert [(plugin, event.event_id) for plugin, event in received] == [("probe", "ring_1")]
    assert received[0][1].speech() == "Le minuteur pâtes est terminé."


async def test_events_from_another_plugin_are_ignored(plugins: Path, tmp_path: Path) -> None:
    received: list[PluginEvent] = []

    async def on_event(plugin_id: str, event: PluginEvent) -> None:
        received.append(event)

    host = host_for(tmp_path, on_event=on_event, trusted=is_repository_plugin)
    tools = load(plugins, host, tmp_path)
    try:
        request = ToolCallRequest(id="c1", name="probe_ring", arguments={"q": "ring_1"})
        await tools.run(request, conversation_id="c_1", profile_id=None, lang="fr", role=None)
        await asyncio.sleep(0.6)
    finally:
        await close(tools)
    assert received == []


async def test_a_plugin_sees_only_its_own_settings(
    plugins: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JARVIS__MEMORY__DB_PATH", "inherited-memory-path")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "inherited-token")
    tools = load(plugins, host_for(tmp_path), tmp_path)
    try:
        outcome = await run(tools, "environment")
    finally:
        await close(tools)
    env: dict[str, str] = outcome.data["env"]
    seen = json.dumps(outcome.data)
    assert "inherited-memory-path" not in seen and "inherited-token" not in seen
    assert "secret-memory" not in seen  # the memory database's path
    assert not [key for key in env if key.startswith("JARVIS__")]
    assert json.loads(env[CONFIG_ENV]) == {"household": {"timezone": "Europe/Brussels"}}
    assert Path(outcome.data["cwd"]) == tmp_path / "data" / "probe"


def test_web_search_gets_neither_the_memory_nor_another_plugins_settings(
    tmp_path: Path,
) -> None:
    web = load_manifest(PLUGINS_DIR / "web_search" / "manifest.yaml")
    settings = config(tmp_path).model_copy(
        update={"household": config(tmp_path).household.model_copy(update={"latitude": 50.85})}
    )
    env = plugin_environment(web, settings)
    assert env.keys() == {"PYTHONUNBUFFERED", "PYTHONIOENCODING", CONFIG_ENV}
    assert json.loads(env[CONFIG_ENV]) == {
        "tools": {
            "searxng_url": "http://localhost:8888",
            "web_search_blocked": list(CHILD_BLOCKED),
        }
    }
    assert "secret-memory" not in json.dumps(env) and "50.85" not in json.dumps(env)
    plugin = PluginHost(settings)
    plugin.handlers(web)
    process = plugin.plugins["web_search"].parameters()
    assert process.command == sys.executable  # never a Windows Store alias
    assert process.args == ["-P", "-m", "jarvis.plugins.web_search"]  # -P: not its folder


@pytest.mark.parametrize(
    ("db_path", "expected"),
    [("data/memory.sqlite3", "{folder}/data/memory.sqlite3"), (":memory:", ":memory:")],
)
def test_the_memory_plugin_gets_the_memory_s_file_from_jarvis_s_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db_path: str, expected: str
) -> None:
    # The plugin runs in its own folder: a relative path would open another file (M2-03).
    monkeypatch.chdir(tmp_path)
    memory = load_manifest(PLUGINS_DIR / "memory" / "manifest.yaml")
    settings = config(tmp_path).model_copy(update={"memory": MemorySettings(db_path=db_path)})
    sent = json.loads(plugin_environment(memory, settings)[CONFIG_ENV])
    assert sent == {"memory": {"db_path": str(Path(expected.format(folder=tmp_path)))}}


@pytest.mark.parametrize("manifest", load_manifests(PLUGINS_DIR), ids=lambda m: m.id)
def test_every_plugin_reads_back_the_settings_jarvis_sends(manifest: Any, tmp_path: Path) -> None:
    # M2-08: the quiet hours went as "21:30:00" and the reminders plugin refused to start.
    settings = config(tmp_path)
    sent = plugin_config(plugin_environment(manifest, settings)[CONFIG_ENV])
    for key in manifest.config:
        section, _, name = key.partition(".")
        assert getattr(getattr(sent, section), name) == getattr(getattr(settings, section), name)


def test_only_python_modules_of_the_repository_are_trusted() -> None:
    weather = load_manifest(PLUGINS_DIR / "weather" / "manifest.yaml")
    assert is_repository_plugin(weather)
    for command in (
        ["python", "-m", "jarvis.plugins_evil"],
        ["python", "jarvis/plugins/weather.py"],
        ["node", "-m", "jarvis.plugins.weather"],
    ):
        assert not is_repository_plugin(weather.model_copy(update={"command": tuple(command)}))


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    # A zombie is dead: under a PID 1 that does not reap orphans, it stays listed.
    return not (stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z")


async def eventually_dead(pid: int) -> bool:
    for _ in range(100):
        if not alive(pid):
            return True
        await asyncio.sleep(0.1)
    return False


async def test_no_plugin_process_outlives_a_closed_host(plugins: Path, tmp_path: Path) -> None:
    tools = load(plugins, host_for(tmp_path), tmp_path)
    pid = (await run(tools, "environment")).data["pid"]
    assert alive(pid)
    await tools.aclose()  # the host is the test's: the registry leaves it running
    assert alive(pid)
    await close(tools)
    assert await eventually_dead(pid)


JARVIS_KILLED = """
import asyncio, sys
from pathlib import Path
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.tool_hub.stdio import PluginHost
from jarvis.shared.config import JarvisConfig, LLMSettings, ToolSettings
from jarvis.shared.engines import ToolCallRequest

async def main():
    tools = ToolSettings(plugin_data_dir=sys.argv[2])
    config = JarvisConfig(llm=LLMSettings(model="m"), tools=tools)
    host = PluginHost(config, trusted=lambda manifest: True)
    services, folder = PluginServices(config=config), Path(sys.argv[1])
    tools = ToolRegistry.load(services, directory=folder, host=host, policy=Policy())
    request = ToolCallRequest(id="c1", name="probe_environment", arguments={"q": "x"})
    _, outcome = await tools.run(
        request, conversation_id="c", profile_id=None, lang="fr", role=None
    )
    print(outcome.data["pid"], flush=True)
    await asyncio.sleep(60)

asyncio.run(main())
"""


async def test_no_plugin_process_outlives_jarvis_killed_hard(plugins: Path, tmp_path: Path) -> None:
    jarvis = subprocess.Popen(
        [sys.executable, "-c", JARVIS_KILLED, str(plugins), str(tmp_path / "data")],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert jarvis.stdout is not None
        pid = int(await asyncio.wait_for(asyncio.to_thread(jarvis.stdout.readline), 30))
        assert alive(pid)
        jarvis.kill()  # no clean-up: TerminateProcess, or SIGKILL
        jarvis.wait(10)
        assert await eventually_dead(pid)
    finally:
        if jarvis.poll() is None:
            jarvis.kill()


async def test_weather_and_web_search_answer_from_their_own_processes(tmp_path: Path) -> None:
    with WorldServer(fixed_world()) as world:
        settings = world.configure(config(tmp_path)).model_copy(
            update={
                "household": config(tmp_path).household.model_copy(
                    update={"latitude": 50.85, "longitude": 4.35}
                )
            }
        )
        tools = ToolRegistry.load(
            PluginServices(config=settings), without=("memory", "time_and_timers")
        )
        try:
            await tools.start()
            for name, arguments in (
                ("weather_forecast", {"day": "tomorrow"}),
                ("web_search", {"query": "Bruxelles"}),
            ):
                request = ToolCallRequest(id="c1", name=name, arguments=arguments)
                _, outcome = await tools.run(
                    request, conversation_id="c", profile_id=None, lang="fr", role=None
                )
                assert outcome.status is ToolStatus.DONE, (name, outcome.summary)
                assert outcome.data
        finally:
            await close(tools)


def without_events(plugins: Path) -> Path:
    path = plugins / "probe" / "manifest.yaml"
    path.write_text(path.read_text("utf-8").replace("events: true", "events: false"), "utf-8")
    return plugins


async def test_a_crash_while_idle_is_noticed_without_a_call(plugins: Path, tmp_path: Path) -> None:
    # Review of M2-02: weather and web search publish no events; their death must still
    # be seen at once, so the next call after the restart window starts them again.
    clock = Clock()
    host = host_for(tmp_path, clock=clock)
    tools = load(without_events(plugins), host, tmp_path)
    try:
        pid = (await run(tools, "environment")).data["pid"]
        os.kill(pid, signal.SIGTERM)
        for _ in range(100):
            if not host.plugins["probe"].running:
                break
            await asyncio.sleep(0.05)
        assert not host.plugins["probe"].running
        clock.now += 61
        assert (await run(tools, "meta")).status is ToolStatus.DONE
    finally:
        await close(tools)


async def test_a_plugin_that_never_answers_holds_neither_calls_nor_the_exit(
    plugins: Path, tmp_path: Path
) -> None:
    # Review of M2-02: a server stuck before its handshake.
    path = plugins / "probe" / "manifest.yaml"
    path.write_text(
        manifest_text(tmp_path, *DECLARED, command='[python, -c, "import time; time.sleep(60)"]'),
        encoding="utf-8",
    )
    clock = Clock()
    tools = load(plugins, host_for(tmp_path, clock=clock, start_timeout_s=1.0), tmp_path)
    started = time.perf_counter()
    await tools.start()  # logged, not raised
    assert (await run(tools, "meta")).status is ToolStatus.FAILED
    clock.now += 61
    assert (await run(tools, "meta")).status is ToolStatus.FAILED  # tried again, bounded
    await close(tools)
    assert time.perf_counter() - started < 20


async def test_an_event_handler_that_fails_does_not_stop_the_plugin(
    plugins: Path, tmp_path: Path
) -> None:
    async def on_event(plugin_id: str, event: PluginEvent) -> None:
        raise RuntimeError("the sink broke")

    host = host_for(tmp_path, on_event=on_event)
    tools = load(plugins, host, tmp_path)
    try:
        await run(tools, "ring", q="ring_2")
        await asyncio.sleep(0.8)
        assert host.plugins["probe"].running
        assert (await run(tools, "meta")).status is ToolStatus.DONE
    finally:
        await close(tools)


@pytest.mark.parametrize(
    ("is_error", "structured", "expected"),
    [
        (True, {"status": "done", "summary": "ok"}, "the plugin reported an error"),
        (False, None, "not a tool result"),
        (False, {"status": "done"}, "not a tool result"),
        (False, {"status": "won", "summary": "ok"}, "not a tool result"),
        (False, {"status": "done", "summary": "x" * 2001}, "not a tool result"),
    ],
)
def test_anything_but_the_envelope_fails(is_error: bool, structured: Any, expected: str) -> None:
    outcome = outcome_from(is_error, structured, trusted=True)
    assert outcome.status is ToolStatus.FAILED and expected in outcome.summary


def test_the_envelope_is_kept_and_speech_only_when_trusted() -> None:
    answer = {"status": "unverified", "summary": "s", "data": {"a": 1}, "speech": "Fait."}
    assert outcome_from(False, answer, trusted=True) == ToolOutcome(
        ToolStatus.UNVERIFIED, "s", {"a": 1}, "Fait."
    )
    assert outcome_from(False, answer, trusted=False).speech is None


def test_protocol_errors_fail() -> None:
    assert error_outcome(CONNECTION_CLOSED, 2).summary == "the plugin stopped"
    assert error_outcome(REQUEST_TIMEOUT, 2.5).summary == "no answer within 2.5 s"
    assert error_outcome(-32603, 2).summary == "plugin error -32603"


async def test_the_evaluations_share_one_process_per_plugin_across_cases(
    plugins: Path, tmp_path: Path
) -> None:
    world = EvalPlugins(config(tmp_path))
    world.host = host_for(tmp_path)
    await world.open()
    try:
        pids = []
        for _ in range(2):
            tools = world.registry(
                fixed_world(), timers=None, memory=None, directory=plugins, policy=Policy()
            )
            pids.append((await run(tools, "environment")).data["pid"])
        assert pids[0] == pids[1]
    finally:
        await world.aclose()


async def test_a_server_without_subscriptions_still_runs(
    plugins: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review of M2-02: an existing MCP server on an older protocol has no `listen`.
    def refused(self: Client, *args: Any, **kwargs: Any) -> Any:
        raise ListenNotSupportedError("2025-11-25")

    monkeypatch.setattr(Client, "listen", refused)
    host = host_for(tmp_path)
    tools = load(without_events(plugins), host, tmp_path)
    try:
        await tools.start()
        assert host.plugins["probe"].running
        assert (await run(tools, "meta")).status is ToolStatus.DONE
    finally:
        await close(tools)


def test_what_a_plugin_sent_stays_out_of_the_sdks_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    try:
        raise ValueError(f"input_value='{STDERR_MARK}'")
    except ValueError:
        logging.getLogger("mcp.client.stdio").exception("Failed to parse JSONRPC message")
    (record,) = [r for r in caplog.records if r.name == "mcp.client.stdio"]
    assert STDERR_MARK not in caplog.text and "ValueError" in record.getMessage()


# M2-03: the repository's timers plugin in its own process.


def timers_config(tmp_path: Path) -> JarvisConfig:
    rings = TimerSettings(ring_interval_s=2.0, ring_timeout_s=10.0)  # the shortest allowed
    return config(tmp_path).model_copy(update={"timers": rings})


def timers_plugin(tmp_path: Path) -> ToolRegistry:
    return ToolRegistry.load(
        PluginServices(config=timers_config(tmp_path)),
        without=("memory", "weather", "web_search"),
    )


async def heard_events(tools: ToolRegistry) -> list[tuple[float, PluginEvent]]:
    heard: list[tuple[float, PluginEvent]] = []

    async def sink(plugin_id: str, event: PluginEvent) -> None:
        assert plugin_id == "time_and_timers"
        heard.append((time.monotonic(), event))

    tools.on_event = sink
    await tools.start()
    return heard


async def call(tools: ToolRegistry, name: str, **arguments: Any) -> ToolOutcome:
    request = ToolCallRequest(id="c1", name=name, arguments=arguments)
    return (await tools.run(request, conversation_id="c", profile_id=None, lang="fr", role=None))[1]


async def until(condition: Any, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)


async def test_the_timers_plugin_rings_repeats_and_stops_from_its_own_process(
    tmp_path: Path,
) -> None:
    tools = timers_plugin(tmp_path)
    try:
        heard = await heard_events(tools)
        started = await call(tools, "timer_start", label="pâtes", minutes=1 / 60)
        assert started.status is ToolStatus.DONE
        ends = time.monotonic() + 1.0
        await until(lambda: len(heard) >= 2, 6.0)
        (first, ring), (second, _) = heard[:2]
        assert first - ends < 1.0  # within 1 s of its end
        assert second - first == pytest.approx(2.0, abs=0.5)  # it repeats
        assert ring.speech() == "Le minuteur pâtes est terminé."

        assert ring.ring_id is not None
        stop = await tools.stop(
            "time_and_timers",
            [ring.ring_id],
            conversation_id="c",
            profile_id=None,
            lang="fr",
            role=None,
        )
        assert stop is not None and stop.speech == "Minuteur pâtes arrêté."
        count = len(heard)
        await asyncio.sleep(2.5)
        assert len(heard) == count  # silent after "stop"
    finally:
        await tools.aclose()


SECTIONS = {"llm", "memory", "timers", "tools"}  # what the plugin needs
TIMERS_KILLED = """
import asyncio, json, sys
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import ToolCallRequest

async def main():
    config = JarvisConfig.model_validate(json.loads(sys.argv[1]))
    tools = ToolRegistry.load(
        PluginServices(config=config), without=("memory", "weather", "web_search")
    )
    for label, minutes in (("riz", 10), ("œufs", 1 / 60)):
        request = ToolCallRequest(
            id="c1", name="timer_start", arguments={"label": label, "minutes": minutes}
        )
        await tools.run(request, conversation_id="c", profile_id=None, lang="fr", role=None)
    print("started", flush=True)
    await asyncio.sleep(60)

asyncio.run(main())
"""


async def test_timers_survive_a_crash_and_one_that_ended_meanwhile_rings_late(
    tmp_path: Path,
) -> None:
    settings = timers_config(tmp_path)
    jarvis = subprocess.Popen(
        [sys.executable, "-c", TIMERS_KILLED, settings.model_dump_json(include=SECTIONS)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert jarvis.stdout is not None
        line = await asyncio.wait_for(asyncio.to_thread(jarvis.stdout.readline), 30)
        assert line.strip() == "started"
        jarvis.kill()  # Jarvis and its plugin die: nothing is cleaned up
        jarvis.wait(10)
    finally:
        if jarvis.poll() is None:
            jarvis.kill()
    await asyncio.sleep(1.5)  # the 1 s timer ends while the plugin is down

    tools = timers_plugin(tmp_path)
    try:
        heard = await heard_events(tools)
        await until(lambda: bool(heard), 5.0)
        (_, late), *_ = heard
        assert late.speech() == "Le minuteur œufs s'est terminé pendant que j'étais indisponible."
        listed = await call(tools, "timer_list", label="all")
        (rice,) = listed.data["timers"]
        assert rice["label"] == "riz" and rice["remaining_s"] == pytest.approx(600, abs=30)
    finally:
        await tools.aclose()


async def test_the_memory_plugin_writes_the_store_jarvis_reads(tmp_path: Path) -> None:
    # ADR 0018's exception: the plugin writes the memory service's file; the recall that
    # builds each question's context reads it in Jarvis's process.
    settings = config(tmp_path)
    store = FactStore(settings.memory.db_path)
    tools = ToolRegistry.load(
        PluginServices(config=settings), without=("time_and_timers", "weather", "web_search")
    )
    try:
        saved = await call(tools, "memory_remember", fact="le chat s'appelle Moustache")
        assert saved.status is ToolStatus.DONE
        assert [fact.text for fact in store.all()] == ["le chat s'appelle Moustache"]
        forgotten = await call(tools, "memory_forget", fact="le chat")
        assert forgotten.status is ToolStatus.DONE and store.all() == []
    finally:
        await tools.aclose()
        store.close()


async def test_the_latency_suite_s_plugins_start_afresh_outside_the_household_s_files(
    tmp_path: Path,
) -> None:
    plugins = EvalPlugins(config(tmp_path), set_by_case=frozenset())
    folder = Path(plugins.config.tools.plugin_data_dir).parent
    assert folder != tmp_path and Path(plugins.config.memory.db_path).parent == folder
    try:
        await plugins.open()
        memory = plugins.memory()
        memory.add("le chat s'appelle Moustache", "fr")
        memory.close()
        tools = plugins.registry(fixed_world(), timers=None, memory=None)
        assert (await call(tools, "timer_start", label="riz", minutes=10)).status is ToolStatus.DONE
        forgotten = await call(tools, "memory_forget", fact="le chat")
        assert forgotten.status is ToolStatus.DONE  # the plugin's process wrote the file

        await plugins.reset(tools)
        assert (await call(tools, "timer_list", label="all")).data["timers"] == []
        memory = plugins.memory()
        memory.add("la lessive est le mardi", "fr")
        memory.close()
        memory = plugins.memory()
        assert memory.all() == []  # emptied for each request
        memory.close()
    finally:
        await plugins.aclose()
    assert not folder.exists()


async def test_what_the_timers_plugin_restores_is_heard_at_once(tmp_path: Path) -> None:
    # Restored before Jarvis listens (review of M2-03): read when the listen starts, not
    # at the next ring, 10 s later by default.
    settings = config(tmp_path).model_copy(update={"timers": TimerSettings()})
    store = TimerStore(Path(settings.tools.plugin_data_dir) / "time_and_timers" / "timers.sqlite3")
    now = time.time()
    store.save(Timer("gâteau", 60, "fr", ends_at=now - 1200))  # missed
    store.save(Timer("œufs", 60, "fr", ends_at=now - 30))  # late
    store.close()
    tools = ToolRegistry.load(
        PluginServices(config=settings), without=("memory", "weather", "web_search")
    )
    try:
        heard = await heard_events(tools)
        await until(lambda: len(heard) >= 2, 3.0)
        said = {(event.kind, event.speech()) for _, event in heard}
        assert said == {
            ("message", t("timer.missed", "fr", name="gâteau")),
            ("ring", t("timer.late", "fr", name="œufs")),
        }
    finally:
        await tools.aclose()


async def test_a_closed_plugin_does_not_start_again(plugins: Path, tmp_path: Path) -> None:
    tools = load(plugins, host_for(tmp_path), tmp_path)
    assert (await run(tools, "meta")).status is ToolStatus.DONE
    await close(tools)
    outcome = await run(tools, "meta")
    assert outcome.status is ToolStatus.FAILED and "not running" in outcome.summary


async def test_a_data_command_s_plugin_exports_the_stored_timers_and_restores_none(
    tmp_path: Path,
) -> None:
    # `jarvis profile export` may run beside Jarvis, or while it is stopped: its timers
    # plugin must not report a missed alarm to nobody, nor ring (M3-01).
    settings = config(tmp_path).model_copy(update={"timers": TimerSettings()})
    path = Path(settings.tools.plugin_data_dir) / "time_and_timers" / "timers.sqlite3"
    store = TimerStore(path)
    now = time.time()
    store.save(Timer("gâteau", 60, "fr", ends_at=now - 1200))  # missed
    store.save(Timer("œufs", 60, "fr", ends_at=now + 600, profile_id="prf_a"))
    store.save(Timer("pâtes", 60, "fr", ends_at=now + 900, profile_id="prf_b"))
    store.close()
    host = PluginHost(settings, data_only=True)
    tools = ToolRegistry.load(
        PluginServices(config=settings),
        without=("memory", "weather", "web_search", "lists", "reminders"),
        host=host,
    )
    try:
        assert set(tools.export_tools()) == {"time_and_timers"}
        outcome = await tools.export("time_and_timers", "prf_a", lang="fr")
        assert outcome is not None and outcome.status is ToolStatus.DONE
        exported = {(timer["label"], timer["profile_id"]) for timer in outcome.data["timers"]}
        assert exported == {("gâteau", None), ("œufs", "prf_a")}  # not another's
    finally:
        await tools.aclose()
        await host.aclose()
    store = TimerStore(path)
    try:
        assert len(store.all()) == 3  # the missed one is left for Jarvis to tell
    finally:
        store.close()


def test_only_a_data_command_s_plugins_are_told_so(tmp_path: Path) -> None:
    timers = load_manifest(PLUGINS_DIR / "time_and_timers" / "manifest.yaml")
    assert DATA_ONLY_ENV not in plugin_environment(timers, config(tmp_path))
    told = plugin_environment(timers, config(tmp_path), data_only=True)
    assert told[DATA_ONLY_ENV] == "1"
