"""Run a plugin as an MCP server over stdio (ADR 0004, ADR 0018; ticket M2-02).

This runs in the plugin's own process. A repository plugin's module ends with
`if __name__ == "__main__": main("<id>", create)`; `tool-hub` starts it with
`python -m jarvis.plugins.<id>`.

- **Tools.** The server lists the manifest's tools and runs the plugin's handlers. Each
  answer is the normalised envelope, as structured content.
- **Per call.** `_meta` gives the person, the language, the device, the conversation and,
  for a child's call to a plugin whose manifest asks, strict safe search (`jarvis/...`).
- **Configuration.** The plugin's settings arrive in `JARVIS_PLUGIN_CONFIG`: only the keys
  its manifest names. No `.env` file or `JARVIS__` variable is read here.
- **Events.** They are published on the `jarvis://events` resource. Jarvis listens to it
  and reads the pending events.
- **Logs.** They go to stderr. `tool-hub` keeps stderr in a local file and never copies
  it into Jarvis's own logs.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.subscriptions import InMemorySubscriptionBus, ListenHandler, ResourceUpdated
from pydantic import ValidationError

from jarvis.services.tool_hub.manifest import PLUGINS_DIR, PluginManifest, load_manifest
from jarvis.services.tool_hub.plugin import (
    Factory,
    Handler,
    PluginEvent,
    PluginServices,
    ToolContext,
    ToolOutcome,
)
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.events import ToolStatus

log = logging.getLogger(__name__)

CONFIG_ENV = "JARVIS_PLUGIN_CONFIG"
DATA_ONLY_ENV = "JARVIS_PLUGIN_DATA_ONLY"  # "1": started by a data command (M3-01)
EVENTS_URI = "jarvis://events"
META = "jarvis/"  # the prefix of Jarvis's `_meta` keys


def plugin_config(text: str) -> JarvisConfig:
    """The configuration a plugin receives: its own keys, the defaults for the rest."""
    sections = json.loads(text or "{}")
    if not isinstance(sections, dict):
        raise ValueError(f"{CONFIG_ENV} must hold a JSON object")
    # No model here; `_env_file=None`: the plugin's folder is not Jarvis's.
    return JarvisConfig(_env_file=None, llm=LLMSettings(model="none"), **sections)  # type: ignore[call-arg]


def main(plugin_id: str, create: Factory, *, directory: Path = PLUGINS_DIR) -> None:
    """Serve the repository plugin `plugin_id` over stdio until Jarvis closes it."""
    serve(load_manifest(directory / plugin_id / "manifest.yaml"), create)


def serve(manifest: PluginManifest, create: Factory) -> None:
    # WARNING, as Jarvis: httpx logs every request URL at INFO, a search or the
    # household's coordinates (review of M2-02).
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    anyio.run(serve_stdio, manifest, create)


async def serve_stdio(manifest: PluginManifest, create: Factory) -> None:
    server = PluginServer(
        manifest,
        create,
        plugin_config(os.environ.get(CONFIG_ENV, "")),
        data_only=os.environ.get(DATA_ONLY_ENV) == "1",
    )
    async with stdio_server() as (read, write):
        await server.server.run(read, write, server.server.create_initialization_options())


class PluginServer:
    def __init__(
        self,
        manifest: PluginManifest,
        create: Factory,
        config: JarvisConfig,
        *,
        data_only: bool = False,
    ) -> None:
        self._manifest = manifest
        self._bus = InMemorySubscriptionBus()
        self._pending: dict[str, PluginEvent] = {}
        self._services = PluginServices(
            config=config, publish=self.publish, data_dir=Path.cwd(), data_only=data_only
        )
        self._handlers: Mapping[str, Handler] = create(self._services)
        self._tools = [
            types.Tool(name=tool.name, description=tool.description, input_schema=tool.parameters)
            for tool in manifest.tools
        ]
        self.server: Server[Any] = Server(
            manifest.id,
            version=manifest.version,
            on_list_tools=self._list_tools,
            on_call_tool=self._call_tool,
            on_list_resources=self._list_resources,
            on_read_resource=self._read_resource,
            on_subscriptions_listen=ListenHandler(self._bus),
            lifespan=self._lifespan,
        )

    @contextlib.asynccontextmanager
    async def _lifespan(self, server: Server[Any]) -> AsyncIterator[None]:
        # A data command's plugin restores nothing: the running Jarvis's does (M3-01).
        for start in [] if self._services.data_only else self._services.on_start:
            await start()
        try:
            yield None
        finally:
            for stop in self._services.on_stop:
                with contextlib.suppress(Exception):
                    await stop()

    async def publish(self, event: PluginEvent) -> None:
        self._pending[event.event_id] = event
        await self._bus.publish(ResourceUpdated(uri=EVENTS_URI))

    async def _list_tools(
        self, ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=self._tools)

    async def _call_tool(
        self, ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        handler = self._handlers.get(params.name)
        if handler is None:
            return _result(ToolOutcome(ToolStatus.FAILED, f"unknown tool {params.name[:64]!r}"))
        meta = {
            key.removeprefix(META): value
            for key, value in dict(getattr(ctx, "meta", None) or {}).items()
            if key.startswith(META) and isinstance(value, str)
        }
        context = ToolContext(
            call_id="",
            conversation_id=meta.get("conversation_id", ""),
            profile_id=meta.get("profile_id"),
            lang=meta.get("lang", "fr"),
            device_id=meta.get("device_id"),
            safe_search="strict" if meta.get("safe_search") == "strict" else None,
        )
        try:
            outcome = await handler(dict(params.arguments or {}), context)
        except ValidationError as exc:
            fields = ", ".join(".".join(str(p) for p in e["loc"]) or "?" for e in exc.errors())
            outcome = ToolOutcome(ToolStatus.FAILED, f"invalid arguments: {fields}")
        except Exception as exc:
            log.exception("tool %s crashed", params.name)  # stderr: a local file only
            outcome = ToolOutcome(ToolStatus.FAILED, type(exc).__name__)
        return _result(outcome)

    async def _list_resources(
        self, ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListResourcesResult:
        events = types.Resource(uri=EVENTS_URI, name="events", mime_type="application/json")
        return types.ListResourcesResult(resources=[events])

    async def _read_resource(
        self, ctx: Any, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        if str(params.uri) != EVENTS_URI:
            raise ValueError("unknown resource")
        events, self._pending = list(self._pending.values()), {}
        text = json.dumps([event.model_dump(mode="json") for event in events])
        contents = types.TextResourceContents(
            uri=EVENTS_URI, mime_type="application/json", text=text
        )
        return types.ReadResourceResult(contents=[contents])


def _result(outcome: ToolOutcome) -> types.CallToolResult:
    envelope = {
        "status": outcome.status.value,
        "summary": outcome.summary,
        "data": outcome.data,
        "speech": outcome.speech,
    }
    text = types.TextContent(type="text", text=json.dumps(envelope, ensure_ascii=False))
    return types.CallToolResult(content=[text], structured_content=envelope)
