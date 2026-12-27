""" "Stop everything" in the registry (ticket M3-07): calls waiting for their yes become
denied, running calls are cancelled, logged `interrupted`, their effect unknown."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from typing import Any

import pytest

from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub import registry as registry_module
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import Halted, ToolRegistry
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

from .test_action_log import Recorder
from .test_confirmation import CLEARED, RESOLVED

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

        {"name": "pantry.stop", "description": "Stop all.", "category": "lists",
         "side_effect": "reversible",
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
        {"name": "pantry.quick", "description": "Quick.", "category": "lists",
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

        self.halted: Halted | None = None

        async def stop(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.halted = await self.tools.halt(lang=context.lang)
            return ToolOutcome(ToolStatus.DONE, "stopped")

        async def quick(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.started.set()
            return ToolOutcome(ToolStatus.DONE, "done")

        manifest = PluginManifest.model_validate(MANIFEST)
        handlers = {"pantry.clear": clear, "pantry.fill": fill, "pantry.stop": stop}
        self.tools = ToolRegistry(
            self.policy,
            [(manifest, {**handlers, "pantry.quick": quick})],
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
    denied, yes = pantry.recorder.lines[-2:]  # the halt's line, then the late yes's
    assert (denied["kind"], denied["decision"], denied["reason"]) == (
        "decided",
        "denied",
        "refused: stopped: stop everything",
    )
    assert yes["reason"] == "refused: stopped: stop everything; yes heard"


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
    assert pantry.recorder.lines[-1]["reason"] == "refused: stopped: stop everything; yes heard"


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


async def test_a_tool_that_stops_everything_is_not_cut_itself() -> None:
    pantry = Pantry()
    outcome = await asyncio.wait_for(pantry.run("pantry_stop"), timeout=5)
    assert (outcome.status, outcome.summary) == (ToolStatus.DONE, "stopped")
    assert pantry.halted is not None and pantry.halted.interrupted == []


async def test_a_call_that_ended_as_everything_stops_is_not_counted_cut() -> None:
    # Its handler returned, its turn not yet woken: it is not cancelled, it was done.
    pantry = Pantry()
    running = asyncio.ensure_future(pantry.run("pantry_quick"))
    await pantry.started.wait()
    halted = await pantry.tools.halt(lang="fr")
    assert halted.interrupted == []
    assert (await running).status is ToolStatus.DONE


async def test_a_yes_whose_check_is_cut_by_stop_everything_runs_nothing() -> None:
    # Resolved again at the yes (M3-06), the list is being found when everything stops:
    # not "what it acts on changed", the call is stopped.
    cleared: list[dict[str, Any]] = []
    asked: list[str] = []
    later: list[asyncio.Task[Halted]] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        cleared.append(arguments)
        return CLEARED

    async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        asked.append(arguments["list"])
        if len(asked) > 1:  # at the yes
            later.append(asyncio.ensure_future(tools.halt(lang="fr")))
            await asyncio.Event().wait()
        return ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"})

    recorder = Recorder()
    manifest = PluginManifest.model_validate(RESOLVED)
    handlers = {"pantry.clear": clear, "pantry.find": find}
    tools = ToolRegistry(Policy(), [(manifest, handlers)], action_log=recorder)
    request = ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": "courses"})
    _, held = await tools.run(request, conversation_id="c", profile_id=None, lang="fr", role=None)
    assert held.awaiting is not None
    _, outcome = await tools.confirm(held.awaiting.id, lang="fr")
    assert (outcome.status, outcome.summary) == (ToolStatus.FAILED, "stopped: stop everything")
    assert outcome.speech == t("confirm.not_done", "fr") and cleared == []
    assert recorder.lines[-1]["reason"] == "refused: stopped: stop everything; yes heard"


async def test_a_check_cut_before_the_restatement_is_said_not_done() -> None:
    # The list is being found when everything stops: the clear never ran, nothing waits.
    asked: list[str] = []
    later: list[asyncio.Task[Halted]] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        raise AssertionError("never run")

    async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        asked.append(arguments["list"])
        later.append(asyncio.ensure_future(tools.halt(lang="fr")))
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    manifest = PluginManifest.model_validate(RESOLVED)
    tools = ToolRegistry(Policy(), [(manifest, {"pantry.clear": clear, "pantry.find": find})])
    request = ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": "courses"})
    _, outcome = await tools.run(
        request, conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert outcome.awaiting is None and outcome.status is not ToolStatus.DONE
    assert outcome.summary == "interrupted by stop everything"  # the turn stops its round
    assert outcome.speech == t("confirm.not_done", "fr")  # not "je ne sais pas"


async def test_a_handler_that_swallows_the_cancel_is_not_counted_cut() -> None:
    # It caught the cancellation and finished its work: done, not interrupted.
    started = asyncio.Event()

    async def fill(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        started.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
        return ToolOutcome(ToolStatus.DONE, "filled")

    pantry = Pantry()
    pantry.tools._tools["pantry_fill"] = dataclasses.replace(
        pantry.tools._tools["pantry_fill"], handler=fill
    )
    running = asyncio.ensure_future(pantry.run("pantry_fill"))
    await started.wait()
    halted = await pantry.tools.halt(lang="fr")
    assert halted.interrupted == []
    assert (await running).status is ToolStatus.DONE


async def test_a_late_yes_after_the_halt_is_said_not_done() -> None:
    pantry = Pantry()
    held = await pantry.run("pantry_clear")
    assert held.awaiting is not None
    await pantry.tools.halt(lang="fr")
    _, late = await pantry.tools.confirm(held.awaiting.id, lang="fr")
    assert late.speech == t("confirm.not_done", "fr") and late.summary == "stopped: stop everything"


async def test_a_late_yes_after_two_halts_is_still_said_not_done_and_logged() -> None:
    pantry = Pantry()
    held = await pantry.run("pantry_clear")
    assert held.awaiting is not None
    await pantry.tools.halt(lang="fr")
    await pantry.tools.halt(lang="fr")  # said twice
    _, late = await pantry.tools.confirm(held.awaiting.id, lang="fr", given_by="prf_a")
    assert late.speech == t("confirm.not_done", "fr")
    assert (
        pantry.recorder.lines[-1]["reason"] == "refused: stopped: stop everything; yes from prf_a"
    )


async def test_a_call_whose_time_for_a_yes_ran_out_is_not_denied_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(registry_module, "HOLD_S", 0.0)  # its time is up at once
    pantry = Pantry()
    held = await pantry.run("pantry_clear")
    assert held.awaiting is not None
    halted = await pantry.tools.halt(lang="fr")
    assert halted.denied == []


async def test_a_cut_reading_is_not_listed_as_an_action_under_way() -> None:
    later: list[asyncio.Task[Halted]] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        raise AssertionError("never run")

    async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        later.append(asyncio.ensure_future(tools.halt(lang="fr")))
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    manifest = PluginManifest.model_validate(RESOLVED)
    tools = ToolRegistry(Policy(), [(manifest, {"pantry.clear": clear, "pantry.find": find})])
    request = ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": "courses"})
    await tools.run(request, conversation_id="c", profile_id=None, lang="fr", role=None)
    assert (await later[0]).interrupted == []


async def test_the_calls_halts_denied_are_kept_for_a_late_yes_within_a_bound() -> None:
    pantry = Pantry()
    for _ in range(3):  # many halts, each with calls waiting: memory stays bounded
        for i in range(registry_module.MAX_AWAITING):
            request = ToolCallRequest(id=f"c{_}_{i}", name="pantry_clear", arguments={"list": "l"})
            await pantry.tools.run(
                request, conversation_id="c", profile_id=None, lang="fr", role=None
            )
        await pantry.tools.halt(lang="fr")
    assert len(pantry.tools._stopped) == registry_module.MAX_AWAITING


async def test_a_call_whose_reading_ends_after_a_halt_is_not_held() -> None:
    # The halt lands while the list is found, which ends anyway: nothing waits for a yes.
    found = ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"})

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        raise AssertionError("never run")

    async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        with contextlib.suppress(asyncio.CancelledError):
            await tools.halt(lang="fr")  # as if from elsewhere: this read is not cut
        return found

    recorder = Recorder()
    manifest = PluginManifest.model_validate(RESOLVED)
    handlers = {"pantry.clear": clear, "pantry.find": find}
    tools = ToolRegistry(Policy(), [(manifest, handlers)], action_log=recorder)
    request = ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": "courses"})
    _, outcome = await tools.run(
        request, conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert outcome.awaiting is None and outcome.status is ToolStatus.FAILED
    assert outcome.summary == "stopped: stop everything" and tools._awaiting == {}
    assert recorder.lines[-1]["reason"].startswith("refused: stopped: stop everything")


async def test_a_cut_reading_is_answered_failed() -> None:
    later: list[asyncio.Task[Halted]] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        raise AssertionError("never run")

    async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        later.append(asyncio.ensure_future(tools.halt(lang="fr")))
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    manifest = PluginManifest.model_validate(RESOLVED)
    tools = ToolRegistry(Policy(), [(manifest, {"pantry.clear": clear, "pantry.find": find})])
    request = ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": "courses"})
    _, outcome = await tools.run(
        request, conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert outcome.status is ToolStatus.FAILED  # never ran: not "unverified"


async def test_a_stopped_call_is_forgotten_once_its_time_for_a_yes_is_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its arguments are not kept past the time a yes could come (as `_awaiting`).
    pantry = Pantry()
    held = await pantry.run("pantry_clear")
    assert held.awaiting is not None
    await pantry.tools.halt(lang="fr")
    assert list(pantry.tools._stopped) == [held.awaiting.id]
    with monkeypatch.context() as later:
        later.setattr(registry_module.time, "monotonic", lambda: 10.0**12)
        pantry.tools._drop_expired()
    assert pantry.tools._stopped == {}
