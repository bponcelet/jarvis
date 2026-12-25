"""A turn whose model calls an irreversible tool (ticket M3-06): Jarvis restates the call
and waits for the person's yes; the model is not asked again, and nothing runs."""

from __future__ import annotations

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

from ..tool_hub.test_confirmation import MANIFEST, pantry
from .test_turn import ScriptedLLM, said, text

RESTATED = t("list.confirm_clear", "fr", list="courses")


def clear(*lists: str) -> list[LLMDelta]:
    requests = [
        ToolCallRequest(id=f"c{i}", name="pantry_clear", arguments={"list": name})
        for i, name in enumerate(lists)
    ]
    return [*(LLMDelta(tool_call=r) for r in requests), LLMDelta(finish_reason="tool_calls")]


def confirming(llm: ScriptedLLM, *, confirm: bool = True) -> tuple[Turn, list[dict[str, Any]]]:
    tools, _, cleared = pantry()
    current = Turn(
        llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=confirm
    )
    return current, cleared


async def test_an_irreversible_call_is_restated_and_waits_for_the_yes() -> None:
    llm = ScriptedLLM(clear("courses"), text("C'est fait, la liste est vide."))
    current, cleared = confirming(llm)
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert spoken.strip() == RESTATED and cleared == []
    assert current.awaiting is not None
    request, call = current.awaiting
    assert (request.id, call.tool, call.arguments) == ("c0", "pantry.clear", {"list": "courses"})


async def test_the_model_never_gets_to_say_it_is_done_before_the_yes() -> None:
    # Given the refusal back, a model says "c'est fait": it is not asked again.
    llm = ScriptedLLM(clear("courses"), text("C'est fait, la liste est vide."))
    current, _ = confirming(llm)
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert len(llm.requests) == 1 and "C'est fait" not in spoken
    assert "C'est fait" not in current.answer


async def test_without_a_window_to_answer_in_the_turn_says_a_yes_is_needed() -> None:
    llm = ScriptedLLM(clear("courses"), text("C'est fait."))
    current, cleared = confirming(llm, confirm=False)
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert spoken.strip() == t("tool.needs_confirmation", "fr")
    assert current.awaiting is None and cleared == [] and len(llm.requests) == 1


async def test_one_confirmation_is_asked_at_a_time() -> None:
    llm = ScriptedLLM(clear("courses", "cuisine"))
    current, cleared = confirming(llm)
    spoken = "".join(await said(current, "Vide les listes."))
    assert spoken.split() == f"{t('confirm.rest_later', 'fr')} {RESTATED}".split()
    assert current.awaiting is not None and current.awaiting[1].arguments == {"list": "courses"}
    assert cleared == []


def with_add(speech: str | None = "Ajouté.") -> tuple[ToolRegistry, list[dict[str, Any]]]:
    added: list[dict[str, Any]] = []

    async def add(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        added.append(arguments)
        return ToolOutcome(ToolStatus.DONE, "added", speech=speech)

    async def clear_list(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return ToolOutcome(ToolStatus.DONE, "cleared")

    parameters = MANIFEST["tools"][0]["parameters"]
    tool = {"name": "pantry.add", "description": "Add.", "category": "lists",
            "side_effect": "reversible", "parameters": parameters}  # fmt: skip

    async def read(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return ToolOutcome(ToolStatus.DONE, "2 items", {"items": ["lait", "pain"]})

    reading = {**tool, "name": "pantry.read", "side_effect": "none"}
    manifest = PluginManifest.model_validate(
        {**MANIFEST, "tools": [*MANIFEST["tools"], tool, reading]}
    )
    handlers = {"pantry.clear": clear_list, "pantry.add": add, "pantry.read": read}
    return ToolRegistry(Policy(), [(manifest, handlers)]), added


def round_of(*calls: tuple[str, str]) -> list[LLMDelta]:
    requests = [
        ToolCallRequest(id=f"c{i}", name=name, arguments={"list": value})
        for i, (name, value) in enumerate(calls)
    ]
    return [*(LLMDelta(tool_call=r) for r in requests), LLMDelta(finish_reason="tool_calls")]


async def test_a_call_after_the_one_that_waits_is_not_run_before_its_yes() -> None:
    # "Vide la liste et ajoute du lait": run now, the milk would go with the yes.
    tools, added = with_add()
    llm = ScriptedLLM(round_of(("pantry_clear", "courses"), ("pantry_add", "lait")))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Vide la liste de courses et ajoute du lait."))
    assert added == [] and spoken.strip().endswith(RESTATED)
    assert t("confirm.rest_later", "fr") in spoken


async def test_a_call_before_the_one_that_waits_runs_and_the_question_comes_last() -> None:
    tools, added = with_add()
    llm = ScriptedLLM(round_of(("pantry_add", "lait"), ("pantry_clear", "courses")))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Ajoute du lait puis vide la liste de courses."))
    assert added == [{"list": "lait"}] and spoken.split() == f"Ajouté. {RESTATED}".split()


async def test_the_call_waiting_is_kept_in_the_trace_as_not_done() -> None:
    llm = ScriptedLLM(clear("courses"))
    current, _ = confirming(llm)
    await said(current, "Vide la liste de courses.")
    assert '"status": "failed"' in current.trace[-1].content


async def test_data_read_in_a_round_that_waits_is_asked_for_again() -> None:
    # "Qu'y a-t-il sur la liste, et vide-la": the model would have said the items; it is
    # not asked before the yes, so the person hears that the rest comes after.
    tools, _ = with_add()
    llm = ScriptedLLM(round_of(("pantry_read", "courses"), ("pantry_clear", "courses")))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Qu'y a-t-il sur la liste, et vide-la."))
    assert spoken.split() == f"{t('confirm.rest_later', 'fr')} {RESTATED}".split()


async def test_a_call_done_without_its_own_message_is_not_asked_for_again() -> None:
    # Done already: "redemandez-le-moi" would have it done twice.
    tools, added = with_add(speech=None)
    llm = ScriptedLLM(round_of(("pantry_add", "lait"), ("pantry_clear", "courses")))
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Ajoute du lait puis vide la liste de courses."))
    assert added == [{"list": "lait"}]
    assert spoken.split() == f"{t('tool.done', 'fr')} {RESTATED}".split()  # said, not asked


async def test_calls_done_without_their_own_message_are_said_done_once() -> None:
    tools, added = with_add(speech=None)
    calls = round_of(("pantry_add", "lait"), ("pantry_add", "pain"), ("pantry_clear", "courses"))
    llm = ScriptedLLM(calls)
    current = Turn(llm, Conversation(system="s"), registry=tools, conversation_id="c", confirm=True)
    spoken = "".join(await said(current, "Ajoute du lait et du pain, puis vide la liste."))
    assert len(added) == 2
    assert spoken.split() == f"{t('tool.done', 'fr')} {RESTATED}".split()
