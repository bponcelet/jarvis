"""A local stand-in for Open-Meteo and SearXNG, for plugins in their own process (M2-02).

The evaluation suites used to give the plugins an `httpx.MockTransport`. Plugins now
run as MCP servers in their own process, so the suites point the plugins' URLs at this
server on 127.0.0.1 instead. It answers with the case's world, set before each case.
Nothing leaves the machine.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

import httpx

from jarvis.services.memory.store import FactStore
from jarvis.services.tool_hub.manifest import load_manifests
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.tool_hub.stdio import PluginHost
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ToolStatus

if TYPE_CHECKING:
    from jarvis.services.scheduler.timers import Timers

World = Callable[[httpx.Request], httpx.Response]

log = logging.getLogger(__name__)


class WorldServer:
    def __init__(self, world: World) -> None:
        self.world = world
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                request = httpx.Request("GET", f"http://127.0.0.1{self.path}")
                response = server.world(request)
                body = response.read()
                self.send_response(response.status_code)
                self.send_header("Content-Type", response.headers.get("content-type", "text/plain"))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass  # the requests hold the cases' searches: never logged

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._http.server_address[:2]
        return f"http://{host!s}:{port}"

    def configure(self, config: JarvisConfig) -> JarvisConfig:
        """`config` with the plugins' services pointing here."""
        tools = config.tools.model_copy(
            update={"searxng_url": self.url, "weather_url": f"{self.url}/v1/forecast"}
        )
        return config.model_copy(update={"tools": tools})

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._http.shutdown()
        self.close()

    def close(self) -> None:
        self._http.server_close()


# Plugins whose state each case sets (running timers, remembered facts, lists): they run in this
# process, on the case's own `Timers` and `FactStore`, never on the household's files.
SET_BY_CASE = frozenset({"lists", "memory", "reminders", "time_and_timers"})


class EvalPlugins:
    """The plugins of an evaluation run (M2-02).

    By default, the stdio plugins run in their own processes, as in `jarvis talk`, and
    see `WorldServer`. Their folders and the memory's file are in a temporary folder,
    never the household's. `set_by_case` plugins run in this process instead, on the
    `Timers` and `FactStore` each case sets up (the tool suite). `in_process=True` runs
    every plugin in this process with an `httpx.MockTransport`. Unit tests use that
    mode: no process, no socket.
    """

    def __init__(
        self,
        config: JarvisConfig,
        *,
        in_process: bool = False,
        set_by_case: frozenset[str] = SET_BY_CASE,
    ) -> None:
        self.in_process = in_process
        self.set_by_case = set_by_case
        self._server = None if in_process else WorldServer(_nowhere)
        self._folder = None if in_process else Path(tempfile.mkdtemp(prefix="jarvis-eval-"))
        if self._server is not None and self._folder is not None:
            config = self._server.configure(config)
            tools = config.tools.model_copy(
                update={"plugin_data_dir": str(self._folder / "plugins")}
            )
            memory = config.memory.model_copy(
                update={"db_path": str(self._folder / "memory.sqlite3")}
            )
            config = config.model_copy(update={"tools": tools, "memory": memory})
        self.config = config
        self.host = None if in_process else PluginHost(self.config)
        self.start_ms: float | None = None  # the time the plugins took to start
        self._open = False

    async def open(self) -> None:
        if self._open or self._server is None or self.host is None:
            return
        self._open = True
        self._server.__enter__()
        for manifest in load_manifests():
            if manifest.transport == "stdio" and manifest.id not in self.set_by_case:
                self.host.handlers(manifest)
        started = time.perf_counter()
        await self.host.start()
        self.start_ms = (time.perf_counter() - started) * 1000

    def registry(
        self,
        world: World,
        *,
        timers: Timers | None,
        memory: FactStore | None,
        clock: Callable[[], datetime] | None = None,
        **load: Any,
    ) -> ToolRegistry:
        extra: dict[str, Any] = {} if clock is None else {"clock": clock}
        if self._server is None:
            services = PluginServices(
                config=self.config,
                timers=timers,
                memory=memory,
                http_transport=httpx.MockTransport(world),
                **extra,
            )
            return ToolRegistry.load(services, in_process=True, **load)
        self._server.world = world
        services = PluginServices(config=self.config, timers=timers, memory=memory, **extra)
        return ToolRegistry.load(services, host=self.host, in_process=self.set_by_case, **load)

    def memory(self) -> FactStore:
        """An empty fact store for one request: the memory plugin's file when it runs in
        its own process, which writes it (ADR 0018's exception)."""
        if self._folder is None or "memory" in self.set_by_case:
            return FactStore(":memory:")
        store = FactStore(self.config.memory.db_path)
        for fact in store.all():
            store.delete(fact.id)
        return store

    async def reset(self, registry: ToolRegistry) -> None:
        """Cancel the timers a request started in the timers plugin's process, and empty
        the lists: the next request starts afresh, and no ring comes during it."""
        if self._folder is None:
            return
        if "time_and_timers" not in self.set_by_case:
            listed = await _call(registry, "timer_list", {"label": "all"})
            labels = [timer["label"] for timer in listed.data.get("timers", [])]
            for label in [*labels, *listed.data.get("ringing", [])]:
                await _call(registry, "timer_cancel", {"label": label})
        if "lists" not in self.set_by_case:  # every item off: an emptied list goes (M2-05)
            everything = await _call(registry, "list_read", {"list": "la liste"})
            for name in everything.data.get("lists", []):
                listed = await _call(registry, "list_read", {"list": name})
                for item in listed.data.get("items", []):
                    removed = await _call(registry, "list_remove", {"list": name, "item": item})
                    if removed.status is not ToolStatus.DONE:
                        log.warning("a list item was left for the next request")

    async def fill_lists(
        self, registry: ToolRegistry, lists: Mapping[str, Sequence[str]], lang: str
    ) -> None:
        """The household's lists before a request, through the plugin's own tool."""
        for name, items in lists.items():
            for item in items:
                outcome = await _call(registry, "list_add", {"list": name, "item": item}, lang)
                if outcome.status is not ToolStatus.DONE:
                    raise RuntimeError(f"cannot set up the list {name!r}")

    async def aclose(self) -> None:
        if self.host is not None:
            await self.host.aclose()
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)
        if self._server is not None:
            if self._open:
                self._server.__exit__(None, None, None)
            else:
                self._server.close()  # bound at construction, never served
        self._open = False


async def _call(
    registry: ToolRegistry, name: str, arguments: dict[str, Any], lang: str = "fr"
) -> Any:
    request = ToolCallRequest(id=f"reset_{name}", name=name, arguments=arguments)
    _, outcome = await registry.run(
        request, conversation_id="c_eval", profile_id=None, lang=lang, role=None
    )
    return outcome


def _nowhere(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404)
