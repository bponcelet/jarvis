""" "Stop everything" during a turn (ticket M3-07): once a call of the round is cut, the
rest of the round is not run and the model is not asked again."""

from __future__ import annotations

import asyncio
from typing import Any

from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import LLMDelta, ToolCallRequest
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

from ..tool_hub.test_confirmation import MANIFEST
from .test_turn import ScriptedLLM, said, text


def halting() -> tuple[ToolRegistry, list[dict[str, Any]]]:
    """A slow tool during which "stop everything" comes, and a tool that adds."""
    added: list[dict[str, Any]] = []
    tasks: list[asyncio.Task[Any]] = []

    async def slow(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        tasks.append(asyncio.ensure_future(tools.halt(lang="fr")))  # from elsewhere
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def add(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        added.append(arguments)
        return ToolOutcome(ToolStatus.DONE, "added")

    parameters = MANIFEST["tools"][0]["parameters"]
    tool = {"name": "pantry.slow", "description": "Slow.", "category": "lists",
            "side_effect": "reversible", "parameters": parameters}  # fmt: skip
    adding = {**tool, "name": "pantry.add", "description": "Add."}
    manifest = PluginManifest.model_validate({**MANIFEST, "tools": [tool, adding]})
    tools = ToolRegistry(Policy(), [(manifest, {"pantry.slow": slow, "pantry.add": add})])
    return tools, added


def round_of(*names: str) -> list[LLMDelta]:
    requests = [
        ToolCallRequest(id=f"c{i}", name=name, arguments={"list": "courses"})
        for i, name in enumerate(names)
    ]
    return [*(LLMDelta(tool_call=r) for r in requests), LLMDelta(finish_reason="tool_calls")]


async def test_after_a_call_cut_by_stop_everything_the_round_stops() -> None:
    tools, added = halting()
    llm = ScriptedLLM(round_of("pantry_slow", "pantry_add"), text("C'est fait."))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Range et ajoute du lait."))
    assert added == []  # made after the halt, never run
    assert len(llm.requests) == 1  # the model does not get to say "c'est fait"
    assert spoken.split() == f"{t('tool.interrupted', 'fr')} {t('tool.stopped_rest', 'fr')}".split()
    assert '"status": "failed"' in current.trace[-1].content  # the add: not done


async def test_a_call_done_before_the_cut_one_is_kept() -> None:
    tools, added = halting()
    llm = ScriptedLLM(round_of("pantry_add", "pantry_slow"), text("C'est fait."))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Ajoute du lait et range."))
    assert added == [{"list": "courses"}] and len(llm.requests) == 1
    assert spoken.split() == f"{t('tool.done', 'fr')} {t('tool.interrupted', 'fr')}".split()


async def test_a_halt_during_the_round_stops_it_even_if_no_call_was_cut() -> None:
    # A handler that ignores the cancel and finishes: still, everything stopped.
    added: list[dict[str, Any]] = []

    async def stubborn(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        await tools.halt(lang="fr")  # as if from elsewhere, while it runs
        return ToolOutcome(ToolStatus.DONE, "tidied")  # no message: the model would say it

    async def add(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        added.append(arguments)
        return ToolOutcome(ToolStatus.DONE, "added")

    parameters = MANIFEST["tools"][0]["parameters"]
    tool = {"name": "pantry.slow", "description": "Slow.", "category": "lists",
            "side_effect": "reversible", "parameters": parameters}  # fmt: skip
    adding = {**tool, "name": "pantry.add", "description": "Add."}
    manifest = PluginManifest.model_validate({**MANIFEST, "tools": [tool, adding]})
    tools = ToolRegistry(Policy(), [(manifest, {"pantry.slow": stubborn, "pantry.add": add})])
    llm = ScriptedLLM(round_of("pantry_slow", "pantry_add"), text("C'est fait."))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Range et ajoute du lait."))
    assert added == [] and len(llm.requests) == 1  # not "c'est fait" alone: the milk
    assert spoken.split() == f"{t('tool.done', 'fr')} {t('tool.stopped_rest', 'fr')}".split()


async def test_a_halt_between_two_model_rounds_stops_the_next_round() -> None:
    # The first round reads; everything stops while the model writes the second.
    added: list[dict[str, Any]] = []

    async def read(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return ToolOutcome(ToolStatus.DONE, "2 items", {"items": ["pain"]})

    async def add(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        added.append(arguments)
        return ToolOutcome(ToolStatus.DONE, "added")

    parameters = MANIFEST["tools"][0]["parameters"]
    reading = {"name": "pantry.read", "description": "Read.", "category": "lists",
               "side_effect": "none", "parameters": parameters}  # fmt: skip
    adding = {**reading, "name": "pantry.add", "side_effect": "reversible"}
    manifest = PluginManifest.model_validate({**MANIFEST, "tools": [reading, adding]})
    tools = ToolRegistry(Policy(), [(manifest, {"pantry.read": read, "pantry.add": add})])

    class Halting(ScriptedLLM):
        async def stream_chat(self, *args: Any, **kwargs: Any) -> Any:
            if self.requests:  # the second round: the halt comes as it is written
                await tools.halt(lang="fr")
            async for delta in super().stream_chat(*args, **kwargs):
                yield delta

    llm = Halting(round_of("pantry_read"), round_of("pantry_add"), text("C'est fait."))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Lis la liste et ajoute ce qui manque."))
    assert added == [] and len(llm.requests) == 2
    assert t("tool.stopped_rest", "fr") in spoken and "C'est fait" not in spoken
