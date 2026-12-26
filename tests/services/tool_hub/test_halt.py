""" "Stop everything" in the registry (ticket M3-07): calls waiting for their yes become
denied, running calls are cancelled, logged `interrupted`, their effect unknown."""

from __future__ import annotations

import asyncio
from typing import Any

from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

from .test_action_log import Recorder

MANIFEST = {
    "id": "pantry", "version": "0.1.0", "scope": "household", "transport": "in-process",
    "entry": "x:y", "capability": {"fr": "gérer le garde-manger", "en": "run the pantry"},
    "tools": [
        {"name": "pantry.clear", "description": "Empty a list.", "category": "lists",
         "side_effect": "irreversible", "confirm": "list.confirm_clear",
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
        {"name": "pantry.fill", "description": "Fill a list.", "category": "lists",
         "side_effect": "reversible",
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
    ],
}  # fmt: skip


class Pantry:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cleared: list[dict[str, Any]] = []
        self.recorder = Recorder()
        self.policy = Policy()

        async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.cleared.append(arguments)
            return ToolOutcome(ToolStatus.DONE, "list cleared")

        async def fill(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.started.set()
            await asyncio.Event().wait()  # slow: a plugin that does not answer
            raise AssertionError("unreachable")

        manifest = PluginManifest.model_validate(MANIFEST)
        self.tools = ToolRegistry(
            self.policy,
            [(manifest, {"pantry.clear": clear, "pantry.fill": fill})],
            action_log=self.recorder,
        )

    async def run(self, name: str) -> ToolOutcome:
        request = ToolCallRequest(id=f"c_{name}", name=name, arguments={"list": "courses"})
        _, outcome = await self.tools.run(
            request, conversation_id="c", profile_id=None, lang="fr", role=None
        )
        return outcome


async def test_halt_denies_the_calls_waiting_for_their_yes() -> None:
    pantry = Pantry()
    held = await pantry.run("pantry_clear")
    assert held.awaiting is not None
    halted = await pantry.tools.halt(lang="fr")
    assert halted.denied == ["pantry.clear"] and halted.interrupted == []
    _, late = await pantry.tools.confirm(held.awaiting.id, lang="fr")  # a late yes
    assert late.status is ToolStatus.FAILED and pantry.cleared == []
    denied = pantry.recorder.lines[-1]
    assert (denied["kind"], denied["decision"], denied["reason"]) == (
        "decided",
        "denied",
        "stopped: stop everything",
    )


async def test_halt_cancels_a_running_call_logged_interrupted_and_unverified() -> None:
    pantry = Pantry()
    running = asyncio.ensure_future(pantry.run("pantry_fill"))
    await pantry.started.wait()
    halted = await pantry.tools.halt(lang="fr")
    assert halted.interrupted == ["pantry.fill"] and halted.denied == []
    outcome = await running  # the turn goes on: it says what happened
    assert outcome.status is ToolStatus.UNVERIFIED  # AGENTS rule 8: never "undone"
    assert outcome.speech == t("tool.interrupted", "fr")
    executed = pantry.recorder.lines[-1]
    assert (executed["status"], executed["summary"]) == (
        "interrupted",
        "interrupted by stop everything",
    )


async def test_a_barge_in_still_cancels_the_turn_with_its_call() -> None:
    # The turn itself cancelled (a key press): the call is interrupted, the turn stops.
    pantry = Pantry()
    running = asyncio.ensure_future(pantry.run("pantry_fill"))
    await pantry.started.wait()
    running.cancel()
    try:
        await running
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("the turn was not cancelled")
    assert pantry.recorder.lines[-1]["status"] == "interrupted"
    assert (await pantry.tools.halt(lang="fr")).interrupted == []  # nothing left running


async def test_halt_with_nothing_pending_does_nothing() -> None:
    pantry = Pantry()
    halted = await pantry.tools.halt(lang="fr")
    assert halted.denied == [] and halted.interrupted == [] and pantry.recorder.lines == []


async def test_a_yes_for_a_call_made_before_the_halt_runs_nothing() -> None:
    # `policy` halted while the call was still held here (resolved again, or held by
    # another path): the yes is refused, logged denied.
    pantry = Pantry()
    held = await pantry.run("pantry_clear")
    assert held.awaiting is not None
    pantry.policy.halt()
    _, late = await pantry.tools.confirm(held.awaiting.id, lang="fr")
    assert late.status is ToolStatus.FAILED and pantry.cleared == []
    assert late.speech == t("confirm.not_done", "fr")
    assert pantry.recorder.lines[-1]["reason"] == "stopped: stop everything; yes heard"


async def test_a_turn_cancelled_as_everything_stops_is_still_cancelled() -> None:
    # The barge-in that carries "arrête tout" cancels the turn, and the halt its call:
    # the turn stops, it does not go on to say anything.
    pantry = Pantry()
    running = asyncio.ensure_future(pantry.run("pantry_fill"))
    await pantry.started.wait()
    running.cancel()
    halted = await pantry.tools.halt(lang="fr")
    assert halted.interrupted == ["pantry.fill"]
    try:
        await running
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("the turn went on")
    assert pantry.recorder.lines[-1]["status"] == "interrupted"
