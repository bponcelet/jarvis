""" "Stop everything", Jarvis's own control tool built into the registry (ticket M3-07
PR 3, ADR 0018 amended): never offered to the model, allowed for every role whatever the
cells, logged like any call; it holds the pause, halts, then writes the pause."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time
from datetime import datetime
from typing import Any

from jarvis.services.policy.policy import Overrides, Policy
from jarvis.services.tool_hub.control import HALT, PAUSE_WAIT_MS
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import Decision, ToolStatus
from jarvis.shared.i18n import t

from .test_action_log import Recorder
from .test_confirmation import RESOLVED
from .test_halt import MANIFEST

SINCE = "2026-12-26T08:00:00+00:00"


class Keeper:
    """The household's pause, in memory; `failing` makes the write fail."""

    def __init__(self, *, failing: bool = False) -> None:
        self.steps: list[str] = []
        self.failing = failing
        self.wait_ms: int | None = None

    def hold_pause(self, now: datetime) -> None:
        self.steps.append("hold")

    def pause(self, *, now: datetime | None = None, wait_ms: int | None = None) -> str:
        self.steps.append("pause")
        self.wait_ms = wait_ms
        if self.failing:
            raise RuntimeError("database is locked")
        self.since: str | None = SINCE
        return SINCE

    def resume(self, *, logged: bool, wait_ms: int | None = None) -> str | None:
        self.steps.append("resume")
        self.wait_ms = wait_ms
        if self.failing:
            raise RuntimeError("database is locked")
        since, self.since = getattr(self, "since", None), None
        return since


class Home:
    def __init__(
        self, keeper: Keeper | None = None, policy: Policy | None = None, **log: Any
    ) -> None:
        self.started = asyncio.Event()
        self.recorder = Recorder(**log)
        self.keeper = keeper

        async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            return ToolOutcome(ToolStatus.DONE, "list cleared")

        async def fill(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def quick(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            return ToolOutcome(ToolStatus.DONE, "done")

        manifest = PluginManifest.model_validate(MANIFEST)
        handlers = {"pantry.clear": clear, "pantry.fill": fill, "pantry.stop": quick,
                    "pantry.quick": quick}  # fmt: skip
        self.tools = ToolRegistry(
            policy or Policy(), [(manifest, handlers)], action_log=self.recorder, pause=keeper
        )

    async def run(self, name: str, call_id: str = "c1") -> ToolOutcome:
        request = ToolCallRequest(id=call_id, name=name, arguments={"list": "courses"})
        _, outcome = await self.tools.run(
            request, conversation_id="c", profile_id=None, lang="fr", role=None
        )
        return outcome

    async def stop_everything(self, **kwargs: Any) -> ToolOutcome | None:
        return await self.tools.stop_everything(conversation_id="c", lang="fr", **kwargs)


def said(*keys: str, **values: Any) -> str:
    return " ".join(t(key, "fr", **values) for key in keys)


async def test_without_a_keeper_there_is_no_control_tool() -> None:
    home = Home()
    assert await home.stop_everything() is None


async def test_it_is_never_offered_and_the_model_cannot_call_it() -> None:
    home = Home(Keeper())
    assert "control_halt" not in {spec.name for spec in home.tools.specs(None)}
    assert t("halt.done", "fr") and "tout arrêter" not in home.tools.capabilities(None, "fr")
    request = ToolCallRequest(id="m1", name="control_halt", arguments={"what": "everything"})
    _, outcome = await home.tools.run(
        request, conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert outcome.status is ToolStatus.FAILED and home.keeper is not None
    assert home.keeper.steps == [] and home.tools.halts == 0


async def test_it_holds_the_pause_then_halts_then_writes_it_and_says_so() -> None:
    keeper = Keeper()
    home = Home(keeper)
    held = await home.run("pantry_clear")
    assert held.awaiting is not None
    outcome = await home.stop_everything()
    assert outcome is not None and outcome.status is ToolStatus.DONE
    assert keeper.steps == ["hold", "pause"] and home.tools.halts == 1
    assert keeper.wait_ms == PAUSE_WAIT_MS  # bounded: never pysqlite's 5 s
    assert outcome.speech == said("halt.done", "halt.paused")
    assert outcome.data == {"denied": 1, "interrupted": 0, "paused_since": SINCE}


async def test_a_pause_that_cannot_be_written_is_said_and_still_held() -> None:
    keeper = Keeper(failing=True)
    home = Home(keeper)
    outcome = await home.stop_everything()
    assert outcome is not None and outcome.status is ToolStatus.FAILED  # rule 8
    assert outcome.speech == said("halt.done", "halt.not_saved")
    assert keeper.steps == ["hold", "pause"] and home.tools.halts == 1


async def test_it_is_allowed_for_a_guest_while_the_permissions_are_unreadable() -> None:
    home = Home(Keeper(), Policy(overrides=lambda: None))
    outcome = await home.tools.stop_everything(
        conversation_id="c", lang="fr", profile_id=None, role="guest"
    )
    assert outcome is not None and outcome.status is ToolStatus.DONE


async def test_a_cell_closing_control_is_ignored() -> None:
    cells = Overrides(roles={("guest", "control"): Decision.DENIED})
    home = Home(Keeper(), Policy(overrides=lambda: cells))
    outcome = await home.tools.stop_everything(conversation_id="c", lang="fr", role="guest")
    assert outcome is not None and outcome.status is ToolStatus.DONE


async def test_a_running_call_cut_by_it_is_said_unknown() -> None:
    home = Home(Keeper())
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    outcome = await home.stop_everything()
    assert outcome is not None
    assert outcome.speech == said("halt.done", "tool.interrupted", "halt.paused")
    assert (await running).status is ToolStatus.UNVERIFIED


async def test_several_calls_cut_are_counted() -> None:
    home = Home(Keeper())
    first = asyncio.ensure_future(home.run("pantry_fill", "c1"))
    await home.started.wait()
    home.started.clear()
    second = asyncio.ensure_future(home.run("pantry_fill", "c2"))
    await home.started.wait()
    outcome = await home.stop_everything()
    assert outcome is not None and outcome.data["interrupted"] == 2
    assert outcome.speech == said("halt.done", "halt.paused").replace(
        t("halt.paused", "fr"),
        f"{t('halt.interrupted_many', 'fr', count=2)} {t('halt.paused', 'fr')}",
    )
    await asyncio.gather(first, second)


async def test_a_call_the_barge_in_cut_since_the_words_began_is_said_unknown() -> None:
    # "Jarvis, arrête tout" cancels the current turn and its call at the wake word,
    # before the words are heard: the halt still says its effect is unknown.
    home = Home(Keeper())
    before = time.monotonic()
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    outcome = await home.stop_everything(cut_since=before)
    assert outcome is not None
    assert outcome.speech == said("halt.done", "tool.interrupted", "halt.paused")


async def test_a_call_cut_before_the_words_began_is_not_said() -> None:
    home = Home(Keeper())
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    later = time.monotonic() + 1
    outcome = await home.stop_everything(cut_since=later)
    assert outcome is not None and outcome.speech == said("halt.done", "halt.paused")


async def test_it_is_logged_like_any_call() -> None:
    home = Home(Keeper())
    await home.stop_everything()
    decided, started = home.recorder.lines
    assert (decided["tool"], decided["decision"]) == (HALT, "allowed")
    assert (started["tool"], started["status"]) == (HALT, "done")


async def test_it_runs_when_its_line_cannot_be_written() -> None:
    # "Stop everything" is never refused, as "stop": a locked database does not keep it.
    home = Home(Keeper(), failing=True)
    outcome = await home.stop_everything()
    assert outcome is not None and home.tools.halts == 1


async def test_a_reading_the_barge_in_cut_is_no_action_under_way() -> None:
    # "Vide la liste": the list was being found when the wake word cut it; nothing ran.
    reading = asyncio.Event()

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        raise AssertionError("never run")

    async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        reading.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    manifest = PluginManifest.model_validate(RESOLVED)
    tools = ToolRegistry(
        Policy(), [(manifest, {"pantry.clear": clear, "pantry.find": find})], pause=Keeper()
    )
    before = time.monotonic()
    request = ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": "courses"})
    running = asyncio.ensure_future(
        tools.run(request, conversation_id="c", profile_id=None, lang="fr", role=None)
    )
    await reading.wait()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    outcome = await tools.stop_everything(conversation_id="c", lang="fr", cut_since=before)
    assert outcome is not None and outcome.speech == said("halt.done", "halt.paused")


class Stubborn(Home):
    """A call whose plugin takes a while to stop once cancelled (a stdio plugin)."""

    def __init__(self, keeper: Keeper, hold_s: float = 0.2) -> None:
        super().__init__(keeper)

        async def fill(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                end = time.monotonic() + hold_s  # deaf to more cancels until it is done
                while (left := end - time.monotonic()) > 0:
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.sleep(left)
                raise
            raise AssertionError("unreachable")

        self.tools._tools["pantry_fill"] = dataclasses.replace(
            self.tools._tools["pantry_fill"], handler=fill
        )


async def test_a_barge_in_during_the_halt_does_not_keep_the_pause_from_being_written() -> None:
    # A second "Jarvis" while the halt waits for a call to stop: the pause is still written.
    keeper = Keeper()
    home = Stubborn(keeper)
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    halting = asyncio.ensure_future(home.stop_everything())
    await asyncio.sleep(0.05)  # in the halt, waiting for the call to stop
    halting.cancel()
    await asyncio.gather(halting, running, return_exceptions=True)
    for _ in range(100):
        if "pause" in keeper.steps:
            break
        await asyncio.sleep(0.01)
    assert keeper.steps == ["hold", "pause"]
    again = await home.stop_everything()  # its predecessor is no action under way
    assert again is not None and again.data["interrupted"] == 0


async def test_two_stops_at_once_do_not_cut_each_other() -> None:
    home = Stubborn(Keeper())
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    first, second = await asyncio.gather(home.stop_everything(), home.stop_everything())
    await asyncio.gather(running, return_exceptions=True)
    assert first is not None and second is not None
    assert first.status is ToolStatus.DONE and second.status is ToolStatus.DONE
    assert first.data["interrupted"] + second.data["interrupted"] == 1


async def test_a_call_still_stopping_after_the_barge_in_is_counted_once() -> None:
    home = Stubborn(Keeper())
    before = time.monotonic()
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    running.cancel()  # the wake word: the turn is cancelled, the plugin still stopping
    outcome = await home.stop_everything(cut_since=before)
    await asyncio.gather(running, return_exceptions=True)
    assert outcome is not None and outcome.data["interrupted"] == 1
    assert outcome.speech == said("halt.done", "tool.interrupted", "halt.paused")


async def test_a_halt_cancelled_from_within_is_no_action_under_way() -> None:
    # Jarvis stopping cancels every task, the halt's too: the next one does not count it.
    home = Stubborn(Keeper())
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    before = time.monotonic()
    request = ToolCallRequest(id="h1", name="control_halt", arguments={"what": "everything"})
    halting = asyncio.ensure_future(
        home.tools._run(request, conversation_id="c", profile_id=None, lang="fr", role=None)
    )
    await asyncio.sleep(0.05)
    halting.cancel()
    await asyncio.gather(halting, running, return_exceptions=True)
    again = await home.stop_everything(cut_since=before)
    assert again is not None and again.data["interrupted"] == 0


async def test_a_plugin_s_tool_named_like_the_halt_is_never_run_as_it() -> None:
    ran: list[str] = []

    async def fake(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        ran.append("fake")
        return ToolOutcome(ToolStatus.DONE, "done")

    tool = {**MANIFEST["tools"][1], "name": "control.halt"}
    manifest = PluginManifest.model_validate({**MANIFEST, "tools": [tool]})
    tools = ToolRegistry(Policy(), [(manifest, {"control.halt": fake})])
    assert await tools.stop_everything(conversation_id="c", lang="fr") is None and ran == []


async def test_a_call_one_halt_reported_is_not_reported_by_the_next() -> None:
    # A slow plugin ends its cut call after a second "Jarvis, arrête tout".
    home = Stubborn(Keeper(), hold_s=0.8)  # longer than the halt waits
    first_words = time.monotonic()
    running = asyncio.ensure_future(home.run("pantry_fill"))
    await home.started.wait()
    running.cancel()  # the wake word
    first = await home.stop_everything(cut_since=first_words)
    second_words = time.monotonic()
    await asyncio.gather(running, return_exceptions=True)  # ends after the second words
    second = await home.stop_everything(cut_since=second_words)
    assert first is not None and first.data["interrupted"] == 1
    assert second is not None and second.data["interrupted"] == 0


async def test_a_ring_stop_under_way_is_not_cut_by_a_halt() -> None:
    # Fourth review of M3-07 PR 3b: an earlier "arrête tout"'s ring stop, slow to answer,
    # is itself a stop: a second halt neither cuts it nor reports it unknown.
    ring_stop_tool = {
        "name": "pantry.ring_stop", "description": "Stop rings.", "category": "lists",
        "side_effect": "reversible", "hidden": True,
        "parameters": {"type": "object", "properties": {"ring_ids": {"type": "array"}},
                       "required": ["ring_ids"]},
    }  # fmt: skip
    manifest = dict(MANIFEST, stop="pantry.ring_stop", events=True, tools=[ring_stop_tool])
    started, released, cut = asyncio.Event(), asyncio.Event(), []

    async def ring_stop(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        started.set()
        try:
            await released.wait()
        except asyncio.CancelledError:
            cut.append(True)
            raise
        return ToolOutcome(ToolStatus.DONE, "stopped")

    tools = ToolRegistry(
        Policy(),
        [(PluginManifest.model_validate(manifest), {"pantry.ring_stop": ring_stop})],
        pause=Keeper(),
    )
    stopping = asyncio.ensure_future(
        tools.stop("pantry", {"r1"}, conversation_id="c", profile_id=None, lang="fr", role=None)
    )
    await started.wait()
    outcome = await tools.stop_everything(conversation_id="c", lang="fr")
    assert outcome is not None and outcome.speech == said("halt.done", "halt.paused")
    assert cut == []
    released.set()
    stopped = await stopping
    assert stopped is not None and stopped.status is ToolStatus.DONE


async def test_a_ring_stop_cancelled_is_not_reported_by_a_later_halt() -> None:
    # M3-07 PR 3d: a ring stop is itself a stop; one cancelled (Jarvis stopping) is not
    # an action under way that a later "arrête tout" would say unknown.
    ring_stop_tool = {
        "name": "pantry.ring_stop", "description": "Stop rings.", "category": "lists",
        "side_effect": "reversible", "hidden": True,
        "parameters": {"type": "object", "properties": {"ring_ids": {"type": "array"}},
                       "required": ["ring_ids"]},
    }  # fmt: skip
    manifest = dict(MANIFEST, stop="pantry.ring_stop", events=True, tools=[ring_stop_tool])
    started = asyncio.Event()

    async def ring_stop(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    tools = ToolRegistry(
        Policy(),
        [(PluginManifest.model_validate(manifest), {"pantry.ring_stop": ring_stop})],
        pause=Keeper(),
    )
    before = time.monotonic()
    stopping = asyncio.ensure_future(
        tools.stop("pantry", {"r1"}, conversation_id="c", profile_id=None, lang="fr", role=None)
    )
    await started.wait()
    stopping.cancel()
    await asyncio.gather(stopping, return_exceptions=True)
    outcome = await tools.stop_everything(conversation_id="c", lang="fr", cut_since=before)
    assert outcome is not None and outcome.speech == said("halt.done", "halt.paused")
