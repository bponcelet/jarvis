"""A plugin for registry tests: records its calls."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from jarvis.services.tool_hub.plugin import Handler, PluginServices, ToolContext, ToolOutcome
from jarvis.shared.events import ToolStatus

CALLS: list[tuple[str, dict[str, Any], ToolContext]] = []


class TimerArgs(BaseModel):
    label: str


def create(services: PluginServices) -> Mapping[str, Handler]:
    async def timer(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = TimerArgs.model_validate(arguments)
        CALLS.append(("kitchen.timer", arguments, context))
        return ToolOutcome(ToolStatus.DONE, f"timer {args.label} started")

    async def broken(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        raise RuntimeError("the oven exploded")

    async def secret(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        CALLS.append(("kitchen.secret", arguments, context))
        return ToolOutcome(ToolStatus.DONE, "message sent")

    return {"kitchen.timer": timer, "kitchen.broken": broken, "kitchen.secret": secret}


def create_garden(services: PluginServices) -> Mapping[str, Handler]:
    async def water(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return ToolOutcome(ToolStatus.DONE, "watered")

    return {"garden.water": water}


def create_rooms(services: PluginServices) -> Mapping[str, Handler]:
    async def light(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return ToolOutcome(ToolStatus.DONE, "lit")

    return {f"rooms.light_{letter}": light for letter in "abcdefghijkl"}
