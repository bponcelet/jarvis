"""Plugins as MCP servers over stdio, seen from Jarvis (ADR 0004, ADR 0018; ticket M2-02).

`PluginHost` starts one process per plugin and turns each tool of its manifest into a
`Handler`, so the registry and `policy` stay the same whatever the transport.

**The manifest stays the authority.** The model only sees the manifest's description and
schema. A tool the server lists but the manifest does not declare is refused.

**Per call.** `_meta` carries `jarvis/profile_id`, `jarvis/lang`, `jarvis/device_id`,
`jarvis/conversation_id` and, for a child's call to a repository plugin whose manifest
asks for it, `jarvis/safe_search` (M3-09), and nothing more. The answer must be the
normalised envelope; anything else is `failed`. `speech` is kept only from the
repository's plugins (a `python -m jarvis.plugins.` command); from any other plugin, the
result goes to the model as data.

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
from mcp.client.subscriptions import ListenNotSupportedError
from mcp.shared.exceptions import MCPError
from mcp_types import CONNECTION_CLOSED, REQUEST_TIMEOUT, RequestParamsMeta
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import Handler, PluginEvent, ToolContext, ToolOutcome
from jarvis.services.tool_hub.serve import CONFIG_ENV, DATA_ONLY_ENV, EVENTS_URI
from jarvis.shared.config import JarvisConfig
from jarvis.shared.events import ToolStatus

log = logging.getLogger(__name__)

TRUSTED_MODULES = "jarvis.plugins."
START_TIMEOUT_S = 30.0
CLOSE_TIMEOUT_S = 5.0  # the SDK kills a server still running 2 s after its stdin closes
CALL_MARGIN_S = 2.0  # beyond a tool's own timeout: starting, writing
RESTART_AFTER_S = 60.0
# A plugin that rings is restarted without waiting for a call (M2-03): checked this often.
REVIVE_POLL_S = 1.0
STDERR_MAX_BYTES = 1_000_000

EventSink = Callable[[str, PluginEvent], Awaitable[None]]


class _NoPluginOutput(logging.Filter):
    """The SDK's exceptions can quote what a plugin sent (a stdout line, a notification),
    which may hold arguments: keep the message and the exception's type, drop the rest
    (review of M2-02)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info:
            error = record.exc_info[1]
            kind = type(error).__name__ if error is not None else "error"
            record.msg = f"{record.getMessage()} ({kind}; content not logged)"
            record.args = ()
            record.exc_info = None
            record.exc_text = None
        return True


for _sdk in ("mcp.client.stdio", "mcp.client.session"):
    logging.getLogger(_sdk).addFilter(_NoPluginOutput())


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


def plugin_environment(
    manifest: PluginManifest, config: JarvisConfig, *, data_only: bool = False
) -> dict[str, str]:
    """What the plugin's process receives: its own configuration keys and nothing else.

    The MCP SDK adds a dozen variables Windows needs to start a process (SYSTEMROOT,
    PATH, TEMP, the user's folders); none holds a Jarvis setting or a secret.
    """
    sections: dict[str, dict[str, Any]] = {}
    for key in manifest.config:
        section, _, name = key.partition(".")
        value = getattr(config, section).model_dump(mode="json")[name]
        if name.endswith("_path") and isinstance(value, str) and value != ":memory:":
            value = str(Path(value).resolve())  # relative to Jarvis's folder, not the plugin's
        sections.setdefault(section, {})[name] = value
    environment = {
        "PYTHONUNBUFFERED": "1",  # its stderr lines reach stderr.log at once
        "PYTHONIOENCODING": "utf-8",
        CONFIG_ENV: json.dumps(sections),
    }
    if data_only:
        environment[DATA_ONLY_ENV] = "1"
    return environment


class StdioPlugin:
    def __init__(
        self,
        manifest: PluginManifest,
        config: JarvisConfig,
        *,
        on_event: EventSink | None = None,
        restart_after_s: float = RESTART_AFTER_S,
        start_timeout_s: float = START_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        trusted: Callable[[PluginManifest], bool] = is_repository_plugin,
        data_only: bool = False,
    ) -> None:
        if manifest.command is None:
            raise ValueError(f"plugin {manifest.id} has no command")
        self.manifest = manifest
        self.trusted = trusted(manifest)
        # Which profiles are a child's is told to the repository's plugins only (M3-09),
        # as speech and events are heard from them only.
        self._safe_search = manifest.safe_search and self.trusted
        if manifest.safe_search and not self.trusted:
            log.warning(
                "plugin %s asks for safe_search: ignored, not a repository plugin", manifest.id
            )
        self.on_event = on_event
        self._config = config
        self._data_only = data_only
        self._restart_after_s = restart_after_s
        self._start_timeout_s = start_timeout_s
        self._clock = clock
        self._folder = Path(config.tools.plugin_data_dir) / manifest.id
        self._client: Client | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._starting = asyncio.Lock()
        self._started_at: float | None = None
        self._seen: deque[str] = deque(maxlen=256)
        self._warned_untrusted = False
        self._closed = False
        self._revive: asyncio.Task[None] | None = None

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
        if command[0] == "python":
            # Jarvis's own interpreter, never a Windows Store alias. `-P`: the plugin's
            # folder, writable by any plugin, is not put on `sys.path` (review of M2-02).
            program, args = sys.executable, ["-P", *command[1:]]
        else:
            program, args = command[0], list(command[1:])
        return StdioServerParameters(
            command=program,
            args=args,
            env=plugin_environment(self.manifest, self._config, data_only=self._data_only),
            cwd=self._folder,
        )

    async def start(self) -> None:
        """Start the process if it is not running; at most once per `restart_after_s`."""
        if self.manifest.events and self._revive is None and not self._closed:
            # Its timers must ring after a crash while idle, not at the next call.
            self._revive = asyncio.create_task(self._revive_when_stopped())
        async with self._starting:
            if self._closed:
                raise PluginUnavailableError(f"plugin {self.manifest.id} is closed")
            if self.running:
                return
            now = self._clock()
            if self._started_at is not None and now - self._started_at < self._restart_after_s:
                raise PluginUnavailableError(f"plugin {self.manifest.id} is not running")
            self._started_at = now
            await self._finish()  # the stopped process, if any
            self._stop = asyncio.Event()
            ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            ready.add_done_callback(_retrieved)  # its failure is logged below, once
            self._task = asyncio.create_task(self._run(ready), name=f"plugin-{self.manifest.id}")
            try:
                await asyncio.wait_for(asyncio.shield(ready), self._start_timeout_s)
            except Exception as exc:
                # A plugin that never finishes its handshake must not hold calls or the
                # exit (review of M2-02): the SDK then kills its process.
                self._stop.set()
                self._task.cancel()
                log.warning("plugin %s did not start (%s)", self.manifest.id, type(exc).__name__)
                raise PluginUnavailableError(f"plugin {self.manifest.id} did not start") from None
            log.info("plugin %s started", self.manifest.id)

    async def aclose(self) -> None:
        self._closed = True
        if self._revive is not None:
            self._revive.cancel()
            await asyncio.gather(self._revive, return_exceptions=True)
        self._stop.set()
        await self._finish()

    async def _revive_when_stopped(self) -> None:
        """Restart a plugin that sends events once it stopped, at most once per
        `restart_after_s`, until Jarvis closes it."""
        while not self._closed:
            await asyncio.sleep(REVIVE_POLL_S)
            started = self._started_at
            if self.running or (
                started is not None and self._clock() - started < self._restart_after_s
            ):
                continue
            try:
                await self.start()
            except PluginUnavailableError:
                pass  # logged by `start`; tried again after the window
            except Exception as exc:  # never end the revive: the timers must ring
                log.warning("plugin %s restart failed (%s)", self.manifest.id, type(exc).__name__)

    async def _finish(self) -> None:
        """Wait for the runner to close its process, a bounded time, then cancel it."""
        task = self._task
        if task is None or task.done():
            return
        _, pending = await asyncio.wait({task}, timeout=CLOSE_TIMEOUT_S)
        if pending:
            task.cancel()
            await asyncio.wait({task}, timeout=CLOSE_TIMEOUT_S)

    async def call(
        self, tool: str, arguments: dict[str, Any], context: ToolContext, timeout_s: float
    ) -> ToolOutcome:
        """One call, bounded as a whole: starting the plugin, writing and answering."""
        try:
            async with asyncio.timeout(timeout_s + CALL_MARGIN_S):
                return await self._call(tool, arguments, context, timeout_s)
        except TimeoutError:
            return _failed(f"no answer within {timeout_s:g} s")

    async def _call(
        self, tool: str, arguments: dict[str, Any], context: ToolContext, timeout_s: float
    ) -> ToolOutcome:
        try:
            await self.start()
        except PluginUnavailableError:
            return _failed("the plugin is not running")
        client, stop = self._client, self._stop  # this process's, not a later one's
        if client is None:
            return _failed("the plugin is not running")
        try:
            result = await client.call_tool(
                tool,
                arguments,
                meta=cast(RequestParamsMeta, call_meta(context, safe_search=self._safe_search)),
                read_timeout_seconds=timeout_s,
            )
        except MCPError as exc:
            if exc.error.code == CONNECTION_CLOSED:
                stop.set()
                log.warning("plugin %s stopped during a call", self.manifest.id)
            return error_outcome(exc.error.code, timeout_s)
        except Exception as exc:  # the SDK may wrap transport failures in groups
            stop.set()
            log.warning("plugin %s call failed (%s)", self.manifest.id, type(exc).__name__)
            return _failed("the plugin stopped")
        return outcome_from(result.is_error, result.structured_content, trusted=self.trusted)

    async def _run(self, ready: asyncio.Future[None]) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        try:
            # A data command's plugin keeps its own file: the running one's stays whole.
            name = "stderr-data.log" if self._data_only else "stderr.log"
            with _stderr_file(self._folder / name) as errlog:
                transport = stdio_client(self.parameters(), errlog=errlog)
                async with Client(transport, cache=None) as client:
                    listed = (await client.list_tools()).tools
                    self._check({tool.name for tool in listed})
                    self._client = client
                    await self._watch(client, ready)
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

    async def _watch(self, client: Client, ready: asyncio.Future[None]) -> None:
        """Listen to `jarvis://events` until `stop`. The stream also says when the process
        died, events or not, so a crash while idle is noticed at once (review of M2-02).
        A server without subscriptions is only waited on."""
        entered = False
        try:
            async with client.listen(resource_subscriptions=[EVENTS_URI]) as updates:
                entered = True
                ready.set_result(None)
                if self.manifest.events:
                    # What it published before Jarvis listened: a timer restored at start
                    # rings late or is missed before the session exists (review of M2-03).
                    await self._deliver(client)
                stop = asyncio.create_task(self._stop.wait())
                try:
                    while not self._stop.is_set():
                        update = asyncio.create_task(anext(updates))
                        done, _ = await asyncio.wait({update, stop}, return_when="FIRST_COMPLETED")
                        if update not in done:
                            update.cancel()
                            await asyncio.gather(update, return_exceptions=True)
                            break
                        update.result()  # raises when the plugin stopped
                        if self.manifest.events:
                            await self._deliver(client)
                finally:
                    stop.cancel()
        except (MCPError, ListenNotSupportedError):  # a server before 2026-07-28
            if entered:
                raise
            ready.set_result(None)
            await self._stop.wait()

    async def _deliver(self, client: Client) -> None:
        if not self.trusted:
            if not self._warned_untrusted:
                log.warning(
                    "plugin %s sends events: ignored, not a repository plugin", self.manifest.id
                )
                self._warned_untrusted = True
            return
        result = await client.read_resource(EVENTS_URI)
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
                if self.on_event is None:
                    continue
                try:
                    await self.on_event(self.manifest.id, event)
                except Exception as exc:  # the plugin keeps running (review of M2-02)
                    log.warning(
                        "plugin %s: event not handled (%s)", self.manifest.id, type(exc).__name__
                    )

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


def outcome_from(is_error: bool, structured: Any, *, trusted: bool) -> ToolOutcome:
    """A plugin's answer as Jarvis's envelope; anything else is `failed`."""
    if is_error:
        return _failed("the plugin reported an error")
    try:
        envelope = _Envelope.model_validate(structured)
    except ValidationError:
        return _failed("the plugin's answer is not a tool result")
    speech = envelope.speech if trusted else None
    return ToolOutcome(envelope.status, envelope.summary, envelope.data, speech)


def error_outcome(code: int, timeout_s: float) -> ToolOutcome:
    if code == CONNECTION_CLOSED:
        return _failed("the plugin stopped")
    if code == REQUEST_TIMEOUT:
        return _failed(f"no answer within {timeout_s:g} s")
    return _failed(f"plugin error {code}")


class PluginHost:
    """The stdio plugins of one Jarvis run: one process each, closed with `aclose`."""

    def __init__(
        self,
        config: JarvisConfig,
        *,
        on_event: EventSink | None = None,
        restart_after_s: float = RESTART_AFTER_S,
        start_timeout_s: float = START_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        trusted: Callable[[PluginManifest], bool] = is_repository_plugin,
        data_only: bool = False,
    ) -> None:
        """`data_only`: for a data command (`jarvis profile export`, M3-01), maybe beside
        a running Jarvis; the plugins restore, ring and report nothing."""
        self._config = config
        self._data_only = data_only
        self._start_timeout_s = start_timeout_s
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
                start_timeout_s=self._start_timeout_s,
                clock=self._clock,
                trusted=self._trusted,
                data_only=self._data_only,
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


def call_meta(context: ToolContext, *, safe_search: bool) -> dict[str, str]:
    """The `_meta` of a call: Jarvis's keys, those without a value left out, and the
    child's filter only for a plugin allowed to receive it."""
    meta = {
        "jarvis/profile_id": context.profile_id,
        "jarvis/lang": context.lang,
        "jarvis/device_id": context.device_id,
        "jarvis/conversation_id": context.conversation_id,
        # A child's call to a plugin whose manifest asks for it only (M3-09).
        "jarvis/safe_search": context.safe_search if safe_search else None,
    }
    return {key: value for key, value in meta.items() if value is not None}


def _failed(summary: str) -> ToolOutcome:
    return ToolOutcome(ToolStatus.FAILED, summary)
