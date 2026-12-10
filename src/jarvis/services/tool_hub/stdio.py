"""Plugins as MCP servers over stdio, seen from Jarvis (ADR 0004, ADR 0018; ticket M2-02).

`PluginHost` starts one process per plugin and turns each tool of its manifest into a
`Handler`, so the registry and `policy` stay the same whatever the transport.

**The manifest stays the authority.** The model only sees the manifest's description and
schema. A tool the server lists but the manifest does not declare is refused.

**Per call.** `_meta` carries `jarvis/profile_id`, `jarvis/lang`, `jarvis/device_id` and
`jarvis/conversation_id`, and nothing more. The answer must be the normalised envelope;
anything else is `failed`. `speech` is kept only from the repository's plugins (a
`python -m jarvis.plugins.` command); from any other plugin, the result goes to the
model as data.

**Process.**
- A plugin starts with Jarvis's interpreter (`python` in `command`).
- It runs in `data/plugins/<id>/`.
- Its environment holds only its own configuration keys, plus the few variables Windows
  needs to start a process.
- Its stderr goes to `stderr.log` in that folder, never into Jarvis's logs: a traceback
  can hold arguments.
- On Windows, the SDK puts each server in a job object that dies with Jarvis.
- A plugin that stopped is started again at most once a minute; its tools answer
  `failed` meanwhile.

**Events.** A plugin that publishes events (`events: true`) is listened to on
`jarvis://events`. Events come only from the repository's plugins, and are handed to
`on_event`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any, TextIO, cast

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from mcp_types import CONNECTION_CLOSED, REQUEST_TIMEOUT, RequestParamsMeta
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import Handler, PluginEvent, ToolContext, ToolOutcome
from jarvis.services.tool_hub.serve import CONFIG_ENV, EVENTS_URI
from jarvis.shared.config import JarvisConfig
from jarvis.shared.events import ToolStatus

log = logging.getLogger(__name__)

TRUSTED_MODULES = "jarvis.plugins."
START_TIMEOUT_S = 30.0
RESTART_AFTER_S = 60.0
STDERR_MAX_BYTES = 1_000_000

EventSink = Callable[[str, PluginEvent], Awaitable[None]]


class PluginUnavailableError(RuntimeError):
    """The plugin's process is not running and may not be started yet."""


class _Envelope(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: ToolStatus
    summary: str = Field(max_length=2000)
    data: dict[str, Any] = Field(default_factory=dict)
    speech: str | None = Field(default=None, max_length=500)


def is_repository_plugin(manifest: PluginManifest) -> bool:
    """A repository plugin: `python -m jarvis.plugins.<module>`."""
    command = manifest.command or ()
    return (
        len(command) >= 3
        and command[0] == "python"
        and command[1] == "-m"
        and command[2].startswith(TRUSTED_MODULES)
    )


def plugin_environment(manifest: PluginManifest, config: JarvisConfig) -> dict[str, str]:
    """What the plugin's process receives: its own configuration keys and nothing else.

    The MCP SDK adds a dozen variables Windows needs to start a process (SYSTEMROOT,
    PATH, TEMP, the user's folders); none holds a Jarvis setting or a secret.
    """
    sections: dict[str, dict[str, Any]] = {}
    for key in manifest.config:
        section, _, name = key.partition(".")
        values = getattr(config, section).model_dump(mode="json")
        sections.setdefault(section, {})[name] = values[name]
    return {
        "PYTHONUNBUFFERED": "1",  # a late print() would otherwise reach the wire
        "PYTHONIOENCODING": "utf-8",
        CONFIG_ENV: json.dumps(sections),
    }


class StdioPlugin:
    def __init__(
        self,
        manifest: PluginManifest,
        config: JarvisConfig,
        *,
        on_event: EventSink | None = None,
        restart_after_s: float = RESTART_AFTER_S,
        clock: Callable[[], float] = time.monotonic,
        trusted: Callable[[PluginManifest], bool] = is_repository_plugin,
    ) -> None:
        if manifest.command is None:
            raise ValueError(f"plugin {manifest.id} has no command")
        self.manifest = manifest
        self.trusted = trusted(manifest)
        self.on_event = on_event
        self._config = config
        self._restart_after_s = restart_after_s
        self._clock = clock
        self._folder = Path(config.tools.plugin_data_dir) / manifest.id
        self._client: Client | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._starting = asyncio.Lock()
        self._started_at: float | None = None
        self._seen: deque[str] = deque(maxlen=256)

    @property
    def running(self) -> bool:
        return (
            self._client is not None
            and self._task is not None
            and not self._task.done()
            and not self._stop.is_set()
        )

    def parameters(self) -> StdioServerParameters:
        command = self.manifest.command or ()
        program = sys.executable if command[0] == "python" else command[0]
        return StdioServerParameters(
            command=program,
            args=list(command[1:]),
            env=plugin_environment(self.manifest, self._config),
            cwd=self._folder,
        )

    async def start(self) -> None:
        """Start the process if it is not running; at most once per `restart_after_s`."""
        async with self._starting:
            if self.running:
                return
            now = self._clock()
            if self._started_at is not None and now - self._started_at < self._restart_after_s:
                raise PluginUnavailableError(f"plugin {self.manifest.id} is not running")
            self._started_at = now
            if self._task is not None:  # the stopped process, closing
                with contextlib.suppress(Exception):
                    await self._task
            self._stop = asyncio.Event()
            ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            ready.add_done_callback(_retrieved)  # its failure is logged below, once
            self._task = asyncio.create_task(self._run(ready), name=f"plugin-{self.manifest.id}")
            try:
                await asyncio.wait_for(asyncio.shield(ready), START_TIMEOUT_S)
            except Exception as exc:
                self._stop.set()
                log.warning("plugin %s did not start (%s)", self.manifest.id, type(exc).__name__)
                raise PluginUnavailableError(f"plugin {self.manifest.id} did not start") from None
            log.info("plugin %s started", self.manifest.id)

    async def aclose(self) -> None:
        self._stop.set()
        if self._task is not None:
            with contextlib.suppress(Exception):
                await self._task

    async def call(
        self, tool: str, arguments: dict[str, Any], context: ToolContext, timeout_s: float
    ) -> ToolOutcome:
        try:
            await self.start()
        except PluginUnavailableError:
            return _failed("the plugin is not running")
        client = self._client
        if client is None:
            return _failed("the plugin is not running")
        meta = {
            "jarvis/profile_id": context.profile_id,
            "jarvis/lang": context.lang,
            "jarvis/device_id": context.device_id,
            "jarvis/conversation_id": context.conversation_id,
        }
        try:
            result = await client.call_tool(
                tool,
                arguments,
                meta=cast(RequestParamsMeta, {k: v for k, v in meta.items() if v is not None}),
                read_timeout_seconds=timeout_s,
            )
        except MCPError as exc:
            if exc.error.code == CONNECTION_CLOSED:
                self._stop.set()
                log.warning("plugin %s stopped during a call", self.manifest.id)
                return _failed("the plugin stopped")
            if exc.error.code == REQUEST_TIMEOUT:
                return _failed(f"no answer within {timeout_s:g} s")
            return _failed(f"plugin error {exc.error.code}")
        except Exception as exc:  # the SDK may wrap transport failures in groups
            self._stop.set()
            log.warning("plugin %s call failed (%s)", self.manifest.id, type(exc).__name__)
            return _failed("the plugin stopped")
        if result.is_error:
            return _failed("the plugin reported an error")
        try:
            envelope = _Envelope.model_validate(result.structured_content)
        except ValidationError:
            return _failed("the plugin's answer is not a tool result")
        speech = envelope.speech if self.trusted else None
        return ToolOutcome(envelope.status, envelope.summary, envelope.data, speech)

    async def _run(self, ready: asyncio.Future[None]) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        try:
            with _stderr_file(self._folder / "stderr.log") as errlog:
                transport = stdio_client(self.parameters(), errlog=errlog)
                async with Client(transport, cache=None) as client:
                    listed = (await client.list_tools()).tools
                    self._check({tool.name for tool in listed})
                    self._client = client
                    if self.manifest.events:
                        await self._listen(client, ready)
                    else:
                        ready.set_result(None)
                        await self._stop.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                log.warning(
                    "plugin %s stopped (%s); see %s",
                    self.manifest.id,
                    type(exc).__name__,
                    self._folder / "stderr.log",
                )
        finally:
            self._client = None
            if not ready.done():
                ready.set_exception(PluginUnavailableError("stopped before it was ready"))

    async def _listen(self, client: Client, ready: asyncio.Future[None]) -> None:
        async with client.listen(resource_subscriptions=[EVENTS_URI]) as updates:
            ready.set_result(None)
            stop = asyncio.create_task(self._stop.wait())
            try:
                while not self._stop.is_set():
                    update = asyncio.create_task(anext(updates))
                    done, _ = await asyncio.wait({update, stop}, return_when="FIRST_COMPLETED")
                    if update not in done:
                        update.cancel()
                        break
                    update.result()  # raises when the plugin stopped
                    await self._deliver(client)
            finally:
                stop.cancel()

    async def _deliver(self, client: Client) -> None:
        result = await client.read_resource(EVENTS_URI)
        if not self.trusted:
            log.warning("plugin %s sent events: ignored, not a repository plugin", self.manifest.id)
            return
        for contents in result.contents:
            try:
                events = [PluginEvent.model_validate(e) for e in json.loads(contents.text)]  # type: ignore[union-attr]
            except (AttributeError, TypeError, ValueError):
                log.warning("plugin %s sent events Jarvis cannot read", self.manifest.id)
                continue
            for event in events:
                if event.event_id in self._seen:
                    continue
                self._seen.append(event.event_id)
                log.info("plugin %s: event %s", self.manifest.id, event.kind)
                if self.on_event is not None:
                    await self.on_event(self.manifest.id, event)

    def _check(self, listed: set[str]) -> None:
        declared = {tool.name for tool in self.manifest.tools}
        if extra := listed - declared:
            log.warning(
                "plugin %s offers %d tools its manifest does not declare: refused",
                self.manifest.id,
                len(extra),
            )
        if missing := declared - listed:
            log.warning(
                "plugin %s lacks tools of its manifest: %s", self.manifest.id, sorted(missing)
            )


class PluginHost:
    """The stdio plugins of one Jarvis run: one process each, closed with `aclose`."""

    def __init__(
        self,
        config: JarvisConfig,
        *,
        on_event: EventSink | None = None,
        restart_after_s: float = RESTART_AFTER_S,
        clock: Callable[[], float] = time.monotonic,
        trusted: Callable[[PluginManifest], bool] = is_repository_plugin,
    ) -> None:
        self._config = config
        self._trusted = trusted  # tests: a test server stands for a repository plugin
        self._on_event = on_event
        self._restart_after_s = restart_after_s
        self._clock = clock
        self.plugins: dict[str, StdioPlugin] = {}

    @property
    def on_event(self) -> EventSink | None:
        return self._on_event

    @on_event.setter
    def on_event(self, sink: EventSink | None) -> None:
        self._on_event = sink
        for plugin in self.plugins.values():
            plugin.on_event = sink

    def handlers(self, manifest: PluginManifest) -> dict[str, Handler]:
        plugin = self.plugins.get(manifest.id)
        if plugin is None:
            plugin = StdioPlugin(
                manifest,
                self._config,
                on_event=self._on_event,
                restart_after_s=self._restart_after_s,
                clock=self._clock,
                trusted=self._trusted,
            )
            self.plugins[manifest.id] = plugin
        return {tool.name: _handler(plugin, tool.name, tool.timeout_s) for tool in manifest.tools}

    async def start(self) -> None:
        """Start every plugin now; one that cannot start is logged, and retried later."""
        results = await asyncio.gather(
            *(plugin.start() for plugin in self.plugins.values()), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, PluginUnavailableError):
                raise result

    async def aclose(self) -> None:
        await asyncio.gather(*(plugin.aclose() for plugin in self.plugins.values()))


def _handler(plugin: StdioPlugin, tool: str, timeout_s: float) -> Handler:
    async def handler(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return await plugin.call(tool, arguments, context, timeout_s)

    return handler


@contextlib.contextmanager
def _stderr_file(path: Path) -> Iterator[TextIO]:
    """The plugin's stderr, a local diagnostic file, emptied once it grows past 1 MB."""
    mode = "w" if path.exists() and path.stat().st_size > STDERR_MAX_BYTES else "a"
    with path.open(mode, encoding="utf-8", errors="replace") as file:
        yield cast(TextIO, file)


def _retrieved(future: asyncio.Future[None]) -> None:
    if not future.cancelled():
        future.exception()


def _failed(summary: str) -> ToolOutcome:
    return ToolOutcome(ToolStatus.FAILED, summary)
