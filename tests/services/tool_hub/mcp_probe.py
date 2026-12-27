"""A test plugin served over stdio (M2-02): `python mcp_probe.py <manifest.yaml>`.

It reports what its process sees, sleeps, crashes, writes to stderr and publishes an
event, so the tests can check `tool-hub`'s side of the transport.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jarvis.services.tool_hub.manifest import load_manifest
from jarvis.services.tool_hub.plugin import (
    Handler,
    PluginEvent,
    PluginServices,
    ToolContext,
    ToolOutcome,
)
from jarvis.services.tool_hub.serve import serve
from jarvis.shared.events import ToolStatus

STDERR_MARK = "probe-argument-on-stderr"
_background: set[asyncio.Task[None]] = set()


def create(services: PluginServices) -> Mapping[str, Handler]:
    async def meta(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        data = {
            "profile_id": context.profile_id,
            "lang": context.lang,
            "device_id": context.device_id,
            "conversation_id": context.conversation_id,
            "safe_search": context.safe_search,
        }
        return ToolOutcome(ToolStatus.DONE, "context", data, speech="Fait.")

    async def environment(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        data = {
            "env": dict(os.environ),
            "argv": sys.argv,
            "cwd": os.getcwd(),
            "pid": os.getpid(),
            "household": services.config.household.model_dump(mode="json"),
        }
        return ToolOutcome(ToolStatus.DONE, "environment", data)

    async def sleep(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        await asyncio.sleep(float(arguments["seconds"]))
        return ToolOutcome(ToolStatus.DONE, "slept")

    async def crash(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        os._exit(3)

    async def noisy(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        print(f"Traceback: {STDERR_MARK} {arguments['q']}", file=sys.stderr, flush=True)
        return ToolOutcome(ToolStatus.DONE, "wrote to stderr")

    async def ring(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        assert services.publish is not None
        publish = services.publish
        event = PluginEvent(
            event_id=str(arguments["q"]),
            kind="ring",
            message="timer.done",
            values={"name": "pâtes"},
            lang=context.lang,
            device_id=context.device_id,
        )

        async def later() -> None:
            await asyncio.sleep(0.1)
            await publish(event)
            await asyncio.sleep(0.3)
            await publish(event)  # the same event again, after Jarvis read it: said once

        task = asyncio.create_task(later())
        _background.add(task)
        task.add_done_callback(_background.discard)
        return ToolOutcome(ToolStatus.DONE, "will ring")

    async def extra(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return ToolOutcome(ToolStatus.DONE, "should never run")

    return {
        "probe.meta": meta,
        "probe.environment": environment,
        "probe.sleep": sleep,
        "probe.crash": crash,
        "probe.noisy": noisy,
        "probe.ring": ring,
        "probe.extra": extra,
    }


if __name__ == "__main__":
    serve(load_manifest(Path(sys.argv[1])), create)
