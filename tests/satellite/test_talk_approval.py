"""A parent's answer reaches the requester (ticket M3-08, PR 3): said at once on the
satellite if they spoke in the last 2 minutes, otherwise after their next turn; a denial
or a timeout the same way, each from the envelope (AGENTS rule 8)."""

from __future__ import annotations

import asyncio

import pytest

from jarvis.backends.fake import FakeLLM
from jarvis.satellite import talk as talk_module
from jarvis.services.voice_hub.speakers import Identity, Outcome
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.i18n import t
from tests.services.tool_hub.test_approvals import ADD, ASKED, KID, MUM, Desk, Phones

from .test_talk import Harness, said, speakers, voice
from .test_talk_halt import until

CHILD = Identity(Outcome.RECOGNISED, KID, "child", 0.8, voice(0), speech_s=2.0)
PARENT = Identity(Outcome.RECOGNISED, MUM, "parent", 0.8, voice(1), speech_s=2.0)
ALLOWED = f"{t('approval.allowed', 'fr')} C'est noté."
DENIED, EXPIRED = t("approval.denied", "fr"), t("approval.expired", "fr")
LATER = "Il est dix heures."
NAMES = {KID: "Camille", MUM: "Alpha"}


async def asking(*voices: Identity, approval_s: float = 600.0) -> tuple[Harness, Desk, FakeLLM]:
    """The child asks for sweets on the list, which needs a parent's approval."""
    desk = Desk(phones=Phones(), approval_s=approval_s)
    llm = FakeLLM(LATER, tool_calls=[ADD])
    harness = Harness(
        llm=llm,
        heard="Ajoute des bonbons à la liste.",
        tools=lambda: desk.tools,
        identify=speakers(*voices),
        names=lambda: NAMES,
    )
    await harness.ask()
    await until(harness, lambda: ASKED in said(harness))
    await harness.play(100)
    llm.tool_calls = ()
    return harness, desk, llm


async def answered(desk: Desk, *, allow: bool = True) -> None:
    await desk.tools.answer_approval(desk.approval_id(), profile_id=MUM, allow=allow)


async def test_jarvis_says_it_asked_a_parent_and_the_model_says_nothing_more() -> None:
    harness, desk, llm = await asking(CHILD)
    await harness.quit()
    assert said(harness) == ASKED and len(llm.requests) == 1 and desk.ran == []


async def test_an_allow_is_said_at_once_to_a_requester_who_just_spoke() -> None:
    harness, desk, _ = await asking(CHILD)
    await answered(desk)
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    await harness.quit()
    assert said(harness) == f"{ASKED} {ALLOWED}" and desk.ran == [{"item": "bonbons"}]
    assert f"jarvis: {ALLOWED}" in harness.printed


async def test_a_denial_and_a_timeout_are_said_the_same_way() -> None:
    harness, desk, _ = await asking(CHILD)
    await answered(desk, allow=False)
    await until(harness, lambda: said(harness).endswith(DENIED))
    await harness.quit()
    harness, desk, _ = await asking(CHILD, approval_s=0.05)
    await until(harness, lambda: said(harness).endswith(EXPIRED))
    await harness.quit()
    assert desk.ran == []


async def test_a_requester_silent_for_two_minutes_hears_it_after_their_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(talk_module, "RESULT_AT_ONCE_S", -1.0)  # spoke too long ago
    harness, desk, _ = await asking(CHILD, PARENT, CHILD, CHILD)
    await answered(desk)
    await harness.play(200)
    assert not said(harness).endswith(ALLOWED)  # not told at once
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()  # a parent's turn: not theirs to hear
    await until(harness, lambda: said(harness).endswith(LATER))
    await harness.play(100)
    assert ALLOWED not in said(harness)
    await harness.ask()  # the child's next turn: said after its answer
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    await harness.play(100)
    await harness.ask()  # said once: not again after the next one
    await until(harness, lambda: said(harness).endswith(LATER))
    await harness.play(100)
    await harness.quit()
    assert said(harness) == f"{ASKED} {LATER} {LATER} {ALLOWED} {LATER}"


async def test_a_result_that_comes_while_the_requester_speaks_is_said_after_their_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(talk_module, "RESULT_WAIT_S", 0.05)  # gives up waiting at once
    harness, desk, _ = await asking(CHILD, CHILD)
    harness.transcriber.text = "Quelle heure est-il ?"
    harness.keys.press()  # the child is speaking when the answer comes
    await asyncio.sleep(0)
    await answered(desk)
    await harness.play(50)
    assert not said(harness).endswith(ALLOWED)
    await asyncio.sleep(0.1)  # still speaking when the wait gives up
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    await harness.quit()
    assert said(harness) == f"{ASKED} {LATER} {ALLOWED}"  # after the answer, once


async def test_a_read_in_an_approval_cell_is_said_denied() -> None:
    desk = Desk(phones=Phones())
    read = ToolCallRequest(id="r1", name="shop_read", arguments={"list": "courses"})
    harness = Harness(
        llm=FakeLLM(LATER, tool_calls=[read]),
        heard="Lis la liste.",
        tools=lambda: desk.tools,
        identify=speakers(CHILD),
        names=lambda: NAMES,
    )
    await harness.ask()
    await until(harness, lambda: t("approval.no_reads", "fr") in said(harness))
    await harness.quit()
