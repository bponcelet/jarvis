"""A local stand-in for Open-Meteo and SearXNG, for plugins in their own process (M2-02).

The evaluation suites used to give the plugins an `httpx.MockTransport`. Plugins now
run as MCP servers in their own process, so the suites point the plugins' URLs at this
server on 127.0.0.1 instead. It answers with the case's world, set before each case.
Nothing leaves the machine.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

import httpx

from jarvis.services.tool_hub.manifest import load_manifests
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.tool_hub.stdio import PluginHost
from jarvis.shared.config import JarvisConfig

if TYPE_CHECKING:
    from jarvis.services.memory.store import FactStore
    from jarvis.services.scheduler.timers import Timers

World = Callable[[httpx.Request], httpx.Response]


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


class EvalPlugins:
    """The plugins of an evaluation run (M2-02).

    By default, the stdio plugins run in their own processes, as in `jarvis talk`, and
    see `WorldServer`. `in_process=True` runs them in this process with an
    `httpx.MockTransport` instead. Unit tests use that mode: no process, no socket.
    """

    def __init__(self, config: JarvisConfig, *, in_process: bool = False) -> None:
        self.in_process = in_process
        self._server = None if in_process else WorldServer(_nowhere)
        self.config = config if self._server is None else self._server.configure(config)
        self.host = None if in_process else PluginHost(self.config)
        self.start_ms: float | None = None  # the time the plugins took to start
        self._open = False

    async def open(self) -> None:
        if self._open or self._server is None or self.host is None:
            return
        self._open = True
        self._server.__enter__()
        for manifest in load_manifests():
            if manifest.transport == "stdio":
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
        return ToolRegistry.load(services, host=self.host, **load)

    async def aclose(self) -> None:
        if self.host is not None:
            await self.host.aclose()
        if self._server is not None:
            if self._open:
                self._server.__exit__(None, None, None)
            else:
                self._server.close()  # bound at construction, never served
        self._open = False


def _nowhere(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404)
