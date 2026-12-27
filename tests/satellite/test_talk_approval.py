"""A parent's answer reaches the requester (ticket M3-08, PR 3): said at once on the
satellite if they spoke in the last 2 minutes, otherwise after their next turn; a denial
or a timeout the same way, each from the envelope (AGENTS rule 8)."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from jarvis.backends.fake import FakeLLM
from jarvis.satellite import talk as talk_module
from jarvis.satellite.talk import Talk
from jarvis.services.tool_hub.approvals import ApprovalResult
from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.services.voice_hub.speakers import Identity, Outcome
from jarvis.shared.config import AudioSettings
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import ToolCall, ToolStatus
from jarvis.shared.i18n import t
from tests.services.tool_hub.test_approvals import ADD, ASKED, KID, MUM, Desk, Phones

from .test_talk import SETTINGS, Harness, said, speakers, voice
from .test_talk_halt import until

CHILD = Identity(Outcome.RECOGNISED, KID, "child", 0.8, voice(0), speech_s=2.0)
PARENT = Identity(Outcome.RECOGNISED, MUM, "parent", 0.8, voice(1), speech_s=2.0)
ALLOWED = f"{t('approval.allowed', 'fr')} C'est noté."
DENIED, EXPIRED = t("approval.denied", "fr"), t("approval.expired", "fr")
LATER = "Il est dix heures."
NAMES = {KID: "Camille", MUM: "Alpha"}


async def asking(
    *voices: Identity, approval_s: float = 600.0, settings: AudioSettings = SETTINGS
) -> tuple[Harness, Desk, FakeLLM]:
    """The child asks for sweets on the list, which needs a parent's approval."""
    desk = Desk(phones=Phones(), approval_s=approval_s)
    llm = FakeLLM(LATER, tool_calls=[ADD])
    harness = Harness(
        llm=llm,
        heard="Ajoute des bonbons à la liste.",
        tools=lambda: desk.tools,
        identify=speakers(*voices),
        names=lambda: NAMES,
        settings=settings,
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
    assert desk.ran == []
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


CLEAR = ToolCallRequest(id="c1", name="shop_clear", arguments={"list": "courses"})
RESTATED = t("list.confirm_clear", "fr", list="courses")


def talk_of(desk: Desk) -> Talk:
    talk = desk.tools.on_approval_result.__self__  # type: ignore[attr-defined]
    assert isinstance(talk, Talk)
    return talk


async def test_a_result_waits_while_a_restated_call_waits_for_its_yes() -> None:
    # Review of PR 99: said over "je confirme ?", an "ok" to the result would run the call.
    harness, desk, llm = await asking(CHILD, PARENT, PARENT)
    llm.tool_calls = [CLEAR]
    harness.transcriber.text = "Vide la liste de courses."
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(RESTATED))
    await harness.play(300)  # heard to the end: the yes waits
    llm.tool_calls = ()
    await answered(desk)
    await until(harness, lambda: len(desk.ran) == 1)  # the child's call ran
    await harness.play(40, sleep=0.01)  # time enough to begin telling it
    assert said(harness).endswith(RESTATED)  # the yes still waits: nothing said over it
    harness.transcriber.text = "D'accord."
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    await harness.quit()
    assert said(harness) == f"{ASKED} {RESTATED} {t('tool.done', 'fr')} {ALLOWED}"
    assert desk.ran == [{"item": "bonbons"}, {"list": "courses"}]


async def test_a_telling_kept_from_the_lock_by_a_ring_is_not_said_over_a_press() -> None:
    harness, desk, _ = await asking(CHILD, CHILD)
    talk = talk_of(desk)
    harness.transcriber.text = "Quelle heure est-il ?"
    async with talk._speaking:  # e.g. a ring being played when the answer comes
        await answered(desk)
        await harness.play(50)
        harness.keys.press()  # the child presses while the ring plays
        await harness.play(10)
    await harness.play(50)
    assert ALLOWED not in said(harness)  # not said over the child's words
    for _ in range(25):
        harness.input.feed(np.full((960, 4), 0.2, np.float32))
    harness.keys.release()
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    await harness.quit()
    assert said(harness) == f"{ASKED} {LATER} {ALLOWED}"


async def test_a_telling_under_way_ends_with_jarvis() -> None:
    harness, desk, _ = await asking(CHILD)
    talk = talk_of(desk)
    async with talk._speaking:
        await answered(desk)
        await harness.play(50)
        closing = asyncio.ensure_future(harness.quit())
        await harness.play(50)
    await closing
    assert ALLOWED not in said(harness) and not talk._telling


async def test_an_allowed_call_that_failed_is_never_said_noted() -> None:
    harness, desk, _ = await asking(CHILD)
    desk.fail = True
    await answered(desk)
    failed = f"{t('approval.allowed', 'fr')} {t('tool.failed', 'fr')}"
    await until(harness, lambda: said(harness).endswith(failed))
    await harness.quit()
    assert "C'est noté" not in said(harness)


async def test_a_guest_s_result_is_not_told_to_a_recognised_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(talk_module, "RESULT_AT_ONCE_S", -1.0)
    harness, desk, _ = await asking(CHILD, CHILD)
    talk = talk_of(desk)
    guest_call = ToolCall(conversation_id="c", profile_id=None, tool="shop.add", lang="fr")
    await talk.on_approval_result(
        ApprovalResult(
            "apv_1", guest_call, ToolOutcome(ToolStatus.DONE, "", speech="Gamma."), "allowed"
        )
    )
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(LATER))
    await harness.play(100)
    await harness.quit()
    assert "Gamma." not in said(harness)


async def test_results_beyond_the_limit_drop_the_oldest_and_say_so(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(talk_module, "RESULT_AT_ONCE_S", -1.0)
    harness, desk, _ = await asking(CHILD, CHILD)
    talk = talk_of(desk)
    for n in range(talk_module.MAX_NOTES + 1):
        call = ToolCall(conversation_id="c", profile_id=KID, tool="shop.add", lang="fr")
        outcome = ToolOutcome(ToolStatus.DONE, "", speech=f"Numéro {n}.")
        await talk.on_approval_result(ApprovalResult(f"apv_{n}", call, outcome, "denied"))
    assert "approval result dropped" in caplog.text
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(f"Numéro {talk_module.MAX_NOTES}."))
    await harness.quit()
    assert "Numéro 0." not in said(harness) and "Numéro 1." in said(harness)


GUEST = Identity(Outcome.UNKNOWN, None, "guest", 0.3, vector=voice(2), speech_s=2.5)


async def test_a_result_waiting_is_not_said_after_who_is_speaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review of PR 99: "qui me parle ?" is the last thing said, its answer awaited.
    monkeypatch.setattr(talk_module, "RESULT_AT_ONCE_S", -1.0)
    harness, desk, llm = await asking(CHILD, GUEST)
    talk = talk_of(desk)
    guest_call = ToolCall(conversation_id="c", profile_id=None, tool="shop.add", lang="fr")
    outcome = ToolOutcome(ToolStatus.DONE, "", speech="Gamma.")
    await talk.on_approval_result(ApprovalResult("apv_1", guest_call, outcome, "denied"))
    llm.tool_calls = [ADD]  # a guest may not add: who is speaking?
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(t("speaker.who", "fr")))
    await harness.play(100)
    await harness.quit()
    assert "Gamma." not in said(harness)


async def test_a_result_waits_while_who_is_speaking_waits_for_its_answer() -> None:
    harness, desk, llm = await asking(CHILD, GUEST)
    talk = talk_of(desk)
    llm.tool_calls = [ADD]  # a guest may not add: who is speaking?
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(t("speaker.who", "fr")))
    await harness.play(300)  # heard: the name waits
    guest_call = ToolCall(conversation_id="c", profile_id=None, tool="shop.add", lang="fr")
    outcome = ToolOutcome(ToolStatus.DONE, "", speech="Gamma.")
    await talk.on_approval_result(ApprovalResult("apv_1", guest_call, outcome, "denied"))
    await harness.play(40, sleep=0.01)
    await harness.quit()
    assert "Gamma." not in said(harness)


async def test_a_result_cut_by_a_press_is_said_after_the_next_answer() -> None:
    harness, desk, _ = await asking(CHILD, CHILD)
    await answered(desk)
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()  # cuts it before it is heard
    await until(harness, lambda: said(harness).endswith(f"{LATER} {ALLOWED}"))
    await harness.quit()
    assert said(harness) == f"{ASKED} {ALLOWED} {LATER} {ALLOWED}"


async def test_a_result_waits_while_an_unanswered_yes_may_still_come_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Re-review of PR 99: told after "je confirme ?" went unanswered, a "d'accord" to
    # it would get "je n'ai rien fait", about the other request.
    monkeypatch.setattr(talk_module, "RESULT_WAIT_S", 0.3)
    short = SETTINGS.model_copy(update={"follow_up_s": 0.2})
    harness, desk, llm = await asking(CHILD, PARENT, CHILD, settings=short)
    llm.tool_calls = [CLEAR]
    harness.transcriber.text = "Vide la liste de courses."
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(RESTATED))
    await harness.play(300)
    llm.tool_calls = ()
    await answered(desk)
    await until(harness, lambda: len(desk.ran) == 1)
    await harness.play(60, sleep=0.01)  # the window closed, the wait gave up
    assert said(harness).endswith(RESTATED)
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()  # the child's next answered turn
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    await harness.quit()
    assert said(harness) == f"{ASKED} {RESTATED} {LATER} {ALLOWED}"


async def test_the_name_alone_cuts_a_telling_and_it_is_said_later() -> None:
    harness, desk, _ = await asking(CHILD, CHILD)
    talk = talk_of(desk)
    await answered(desk)
    await until(harness, lambda: said(harness).endswith(ALLOWED))
    talk.acknowledge("fr", then=lambda: None)  # "Jarvis" alone: "Oui ?" at once
    yes = t("wake.ack", "fr")
    await until(harness, lambda: said(harness).endswith(yes))
    await harness.play(100)
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(f"{LATER} {ALLOWED}"))
    await harness.quit()
    assert said(harness) == f"{ASKED} {ALLOWED} {yes} {LATER} {ALLOWED}"


async def test_a_result_kept_too_long_is_dropped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(talk_module, "RESULT_AT_ONCE_S", -1.0)
    monkeypatch.setattr(talk_module, "RESULT_KEEP_S", 0.05)
    harness, desk, _ = await asking(CHILD, CHILD)
    await answered(desk)
    await until(harness, lambda: len(desk.ran) == 1)
    await asyncio.sleep(0.1)
    harness.transcriber.text = "Quelle heure est-il ?"
    await harness.ask()
    await until(harness, lambda: said(harness).endswith(LATER))
    await harness.play(100)
    await harness.quit()
    assert ALLOWED not in said(harness)
    assert "approval result too old" in caplog.text
