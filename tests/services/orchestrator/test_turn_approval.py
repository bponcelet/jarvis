"""A turn whose call is asked of the parents (ticket M3-08): Jarvis says it asked, runs
nothing after it in the round, and the model is not asked again (it could say "done")."""

from __future__ import annotations

from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn
from jarvis.shared.engines import LLMDelta, ToolCallRequest
from jarvis.shared.i18n import t

from ..tool_hub.test_approvals import ASKED, KID, Desk, Phones, settle
from .test_turn import ScriptedLLM, said, text


def adds(*items: str) -> list[LLMDelta]:
    requests = [
        ToolCallRequest(id=f"a{i}", name="shop_add", arguments={"item": item})
        for i, item in enumerate(items)
    ]
    return [*(LLMDelta(tool_call=r) for r in requests), LLMDelta(finish_reason="tool_calls")]


def turn(desk: Desk, llm: ScriptedLLM) -> Turn:
    return Turn(
        llm, Conversation(system="s"), registry=desk.tools, conversation_id="c", profile_id=KID
    )


async def test_jarvis_says_it_asked_and_the_model_is_not_asked_again() -> None:
    desk = Desk(phones=Phones())
    llm = ScriptedLLM(adds("bonbons"), text("C'est fait, j'ai ajouté les bonbons."))
    spoken = "".join(await said(turn(desk, llm), "Ajoute des bonbons."))
    assert spoken.strip() == ASKED and len(llm.requests) == 1 and desk.ran == []


async def test_a_call_after_it_in_the_round_is_not_run() -> None:
    desk = Desk(phones=Phones())
    llm = ScriptedLLM(adds("bonbons", "chips"), text("C'est fait."))
    spoken = "".join(await said(turn(desk, llm), "Ajoute des bonbons et des chips."))
    await settle()  # the phones are asked in a task of their own
    assert spoken.split() == f"{ASKED} {t('approval.rest_later', 'fr')}".split()
    assert len(desk.phones.asked) == 1 and len(llm.requests) == 1  # type: ignore[union-attr]


async def test_data_read_beside_it_is_not_given_to_the_model_either() -> None:
    # The model, given the price, would write after the call asked of the parents and
    # could say the sweets were added: asked again once a parent answered.
    desk = Desk(phones=Phones())
    price = ToolCallRequest(id="p0", name="shop_prices", arguments={"item": "bonbons"})
    rounds = [LLMDelta(tool_call=price), *adds("bonbons")]
    llm = ScriptedLLM(rounds, text("C'est fait, deux euros."))
    spoken = "".join(await said(turn(desk, llm), "Combien coûtent les bonbons ? Ajoute-les."))
    assert spoken.split() == f"{ASKED} {t('approval.rest_later', 'fr')}".split()
    assert len(llm.requests) == 1
