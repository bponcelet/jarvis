"""A turn whose model calls an irreversible tool (ticket M3-06): Jarvis restates the call
and waits for the person's yes; the model is not asked again, and nothing runs."""

from __future__ import annotations

from typing import Any

from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn
from jarvis.shared.engines import LLMDelta, ToolCallRequest
from jarvis.shared.i18n import t

from ..tool_hub.test_confirmation import pantry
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
    assert RESTATED in spoken and t("tool.needs_confirmation", "fr") in spoken
    assert current.awaiting is not None and current.awaiting[1].arguments == {"list": "courses"}
    assert cleared == []


async def test_the_call_waiting_is_kept_in_the_trace_as_not_done() -> None:
    llm = ScriptedLLM(clear("courses"))
    current, _ = confirming(llm)
    await said(current, "Vide la liste de courses.")
    assert '"status": "failed"' in current.trace[-1].content
