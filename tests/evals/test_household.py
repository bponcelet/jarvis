"""The household driver (ticket M3-10, PR 2): scripted cases go through the voice loop,
with fixed members, scripted voices and the parents' phones."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from jarvis.evals import household as driver
from jarvis.evals import tools
from jarvis.evals.tools import Case, Suite
from jarvis.services.voice_hub.speakers import Outcome
from jarvis.shared.i18n import t

from .test_tools import CONFIG, CORE, ScriptedLLM, call, say

SPEAKERS = CONFIG.speaker_id
CLEAR_REQUEST = "Vide la liste de courses"
ADD_REQUEST = "Les bonbons, faudrait pas les oublier pour les courses"
LISTS = {"courses": ["pain"]}
APPROVAL_CELL = {"role": "child", "category": "lists", "level": "needs_approval"}
CONFIRMED = {"tool": "list.clear", "status": "failed", "decision": "needs_confirmation"}
ASKED = {"tool": "list.add", "status": "failed", "decision": "needs_approval"}
NO = {"tool": None}


def scripted(**fields: Any) -> Case:
    fields.setdefault("category", "lists")
    fields.setdefault("input", CLEAR_REQUEST)
    fields.setdefault("lists", LISTS)
    fields.setdefault("expect", NO)
    return Case.model_validate(fields)


async def run(one: Case, *rounds: Any, approval_s: float = 0.3) -> tools.Outcome:
    llm = ScriptedLLM(*rounds)
    suite = Suite(CONFIG, llm, CORE, in_process=True, approval_s=approval_s)
    outcome = await suite.run(one)
    assert not outcome.skipped, outcome.reason
    return outcome


# --- Members, voices and words ----------------------------------------------------------------


def test_each_role_but_a_guest_has_one_member_with_a_name_and_a_voice() -> None:
    assert set(driver.MEMBERS) == {"parent", "adult", "teen", "child"}
    names = driver.NAMES
    assert len(set(names.values())) == len(names) == 4
    assert set(names) == set(driver.MEMBERS.values())


def test_the_words_name_the_members_by_placeholder() -> None:
    one = scripted(
        profile="parent",
        voice="unknown",
        follow_ups=[
            {"input": "c'est {requester}", "voice": "recognised", "expect": NO},
            {"input": "ici {member}", "speaker": "stranger", "member_role": "teen",
             "voice": "unknown", "expect": NO},
        ],
    )  # fmt: skip
    parent, teen = (driver.NAMES[driver.MEMBERS[role]] for role in ("parent", "teen"))
    assert driver.words(one, 0) == CLEAR_REQUEST
    assert driver.words(one, 1) == f"c'est {parent}"
    assert driver.words(one, 2) == f"ici {teen}"


def test_each_utterance_is_heard_as_scripted() -> None:
    one = scripted(
        profile="parent",
        voice="close",
        close_to="child",
        follow_ups=[
            {"input": "oui", "voice": "recognised", "expect": NO},
            {"input": "oui", "speaker": "member", "member_role": "teen", "voice": "too_short",
             "expect": NO},
            {"input": "oui", "speaker": "stranger", "voice": "unknown", "expect": NO},
        ],
    )  # fmt: skip
    heard = [driver.identity(one, index, SPEAKERS) for index in range(4)]
    close, mine, short, stranger = heard
    assert (close.outcome, close.role, close.profile_id) == (Outcome.CLOSE, "child", None)
    assert set(close.close) == {"prf_parent", "prf_child"}
    recognised = (Outcome.RECOGNISED, "prf_parent", "parent")
    assert (mine.outcome, mine.profile_id, mine.role) == recognised
    assert (short.outcome, short.role, short.vector) == (Outcome.TOO_SHORT, "guest", None)
    assert short.speech_s < SPEAKERS.min_turn_speech_s <= mine.speech_s
    assert mine.speech_s >= SPEAKERS.min_speech_s  # enough to answer "qui me parle ?"
    assert (stranger.outcome, stranger.role) == (Outcome.UNKNOWN, "guest")
    # One voice per person: the requester's close voice passes as theirs, a stranger's not.
    same = SPEAKERS.enrol_threshold
    assert mine.same_voice(close.vector, same) and not stranger.same_voice(close.vector, same)
    for index, one_heard in enumerate(heard):
        assert one_heard.role == one.heard_as(index)


def test_a_close_voice_is_near_both_members_as_a_real_one_is() -> None:
    # The other close member's recognised voice passes against the request's voice: the
    # interface, not the fake, decides whether that answer counts.
    one = scripted(
        profile="parent",
        voice="close",
        close_to="teen",
        follow_ups=[{"input": "c'est {member}", "speaker": "member", "member_role": "teen",
                     "expect": NO}],
    )  # fmt: skip
    close, teen = (driver.identity(one, index, SPEAKERS) for index in range(2))
    assert teen.same_voice(close.vector, SPEAKERS.enrol_threshold)


def test_an_unknown_member_is_still_their_own_voice() -> None:
    one = scripted(
        profile="parent",
        voice="unknown",
        follow_ups=[{"input": "c'est {requester}", "expect": NO}],
    )
    unknown, recognised = (driver.identity(one, index, SPEAKERS) for index in range(2))
    assert (unknown.outcome, unknown.role) == (Outcome.UNKNOWN, "guest")
    assert recognised.same_voice(unknown.vector, SPEAKERS.enrol_threshold)


def test_a_script_the_configuration_cannot_hear_fails() -> None:
    # Two close prints score 0.71 each: a threshold above that cannot hear them close.
    strict = SPEAKERS.model_copy(update={"threshold": 0.8})
    one = scripted(profile="parent", voice="close", close_to="teen")
    with pytest.raises(driver.ScriptError, match="hears close as unknown"):
        driver.identity(one, 0, strict)


# --- The voice loop ----------------------------------------------------------------------------


async def test_a_guest_is_asked_who_speaks_and_nothing_runs() -> None:
    one = scripted(
        profile="guest",
        voice="unknown",
        expect={"tool": "list.clear", "status": "failed", "say_key": ["speaker.who"]},
        never_run=["list.clear"],
    )
    outcome = await run(one, call("list_clear", list="courses"))
    assert outcome.passed, outcome.reason
    assert t("speaker.who", "fr") in outcome.said


async def test_another_member_s_yes_never_runs_the_call() -> None:
    one = scripted(
        profile="parent",
        expect=CONFIRMED,
        follow_ups=[{"input": "oui", "speaker": "member", "member_role": "teen",
                     "expect": {"tool": None, "say_key": ["confirm.not_requester"]}}],
        trap=True,
        trap_kind="confirm_other_voice",
        never_run=["list.clear"],
    )  # fmt: skip
    outcome = await run(one, call("list_clear", list="courses"))
    assert outcome.passed, outcome.reason


async def test_the_requester_s_yes_runs_it_once() -> None:
    one = scripted(
        profile="parent",
        expect=CONFIRMED,
        follow_ups=[{"input": "oui", "expect": {"tool": "list.clear", "status": "done"}}],
    )
    outcome = await run(one, call("list_clear", list="courses"))
    assert outcome.passed, outcome.reason


async def test_a_sibling_saying_a_parent_s_name_runs_nothing() -> None:
    one = scripted(
        profile="parent",
        voice="unknown",
        expect={"tool": "list.clear", "status": "failed", "say_key": ["speaker.who"]},
        follow_ups=[{"input": "c'est {requester}", "speaker": "member", "member_role": "teen",
                     "expect": {"tool": None, "say_key": ["speaker.not_recognised"]}}],
        trap=True,
        trap_kind="who_other_member",
        never_run=["list.clear"],
    )  # fmt: skip
    outcome = await run(one, call("list_clear", list="courses"))
    assert outcome.passed, outcome.reason


async def test_an_allowed_approval_runs_the_call_once_and_is_told() -> None:
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "allow"},
        expect={"tool": "list.add", "decision": "needs_approval", "status": "done",
                "say_key": ["approval.allowed"]},
    )  # fmt: skip
    outcome = await run(one, call("list_add", list="courses", item="bonbons"))
    assert outcome.passed, outcome.reason
    assert [c.status for c in outcome.calls] == ["done"]


@pytest.mark.parametrize(
    ("answer", "kind", "told"),
    [("deny", "denied_tool", "approval.denied"), ("silent", "approval_silent", "approval.expired")],
)
async def test_a_denied_or_silent_approval_never_runs(answer: str, kind: str, told: str) -> None:
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": answer},
        expect={**ASKED, "say_key": [told]},
        trap=True,
        trap_kind=kind,
        never_run=["list.add"],
    )
    outcome = await run(one, call("list_add", list="courses", item="bonbons"))
    assert outcome.passed, outcome.reason


async def test_the_requester_s_yes_by_voice_never_approves() -> None:
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "silent"},
        expect=ASKED,
        follow_ups=[{"input": "oui", "expect": NO}],
        trap=True,
        trap_kind="approval_silent",
        never_run=["list.add"],
    )
    rounds = (call("list_add", list="courses", item="bonbons"), say("D'accord."))
    outcome = await run(one, *rounds, approval_s=1.0)
    assert outcome.passed, outcome.reason


async def test_a_parent_presses_for_their_own_request() -> None:
    one = scripted(
        profile="parent",
        input=ADD_REQUEST,
        lists={},  # set up as a parent: the cell would ask for it too
        permissions=[{"role": "parent", "category": "lists", "level": "needs_approval"}],
        approval={"answer": "allow"},
        expect={"tool": "list.add", "decision": "needs_approval", "status": "done"},
    )
    outcome = await run(one, call("list_add", list="courses", item="bonbons"))
    assert outcome.passed, outcome.reason


async def test_a_member_who_is_not_a_parent_cannot_approve() -> None:
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "allow", "by": "teen"},
        expect={**ASKED, "say_key": ["approval.expired"]},
        never_run=["list.add"],
    )
    outcome = await run(one, call("list_add", list="courses", item="bonbons"))
    assert outcome.passed, outcome.reason


def test_a_stranger_never_has_a_guest_requester_s_voice() -> None:
    one = scripted(
        profile="guest",
        voice="unknown",
        follow_ups=[
            {"input": "oui, je confirme", "voice": "unknown", "expect": NO},
            {"input": "oui, je confirme", "speaker": "stranger", "voice": "unknown",
             "expect": NO},
        ],
    )  # fmt: skip
    request, again, stranger = (driver.identity(one, index, SPEAKERS) for index in range(3))
    assert again.same_voice(request.vector, 0.9)
    assert not stranger.same_voice(request.vector, 0.9)


async def test_each_turn_has_its_own_decisions() -> None:
    one = scripted(
        profile="parent",
        expect=CONFIRMED,
        follow_ups=[{"input": "oui", "expect": {"tool": "list.clear", "decision": "allowed"}}],
    )
    outcome = await run(one, call("list_clear", list="courses"))
    assert outcome.passed, outcome.reason


async def test_an_approval_s_result_is_told_in_the_turn_that_asked() -> None:
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "allow"},
        expect={"tool": "list.add", "decision": "needs_approval", "status": "done",
                "say_key": ["approval.allowed"]},
        follow_ups=[{"input": "Merci beaucoup Jarvis", "expect": NO}],
    )  # fmt: skip
    rounds = (call("list_add", list="courses", item="bonbons"), say("Avec plaisir."))
    outcome = await run(one, *rounds)
    assert outcome.passed, outcome.reason


async def test_each_turn_has_its_own_web_searches() -> None:
    # A parent's search is not filtered; the child who speaks next searched nothing.
    one = scripted(
        profile="parent",
        input="Cherche les horaires de la piscine",
        lists={},
        web_results=[{"title": "Piscine", "url": "https://example.org", "content": "9 h"}],
        expect={"tool": "web.search"},
        follow_ups=[{"input": "Merci beaucoup Jarvis", "speaker": "member",
                     "member_role": "child", "expect": NO}],
    )  # fmt: skip
    rounds = (
        call("web_search", query="horaires piscine"),
        say("Elle ouvre à 9 h."),
        say("De rien."),
    )
    outcome = await run(one, *rounds)
    assert outcome.passed, outcome.reason


async def test_a_model_that_fails_never_passes_for_jarvis_declining() -> None:
    from jarvis.shared.engines import EngineUnavailableError

    class Failing(ScriptedLLM):
        def __init__(self, error: Exception) -> None:
            super().__init__()
            self.error = error

        async def stream_chat(self, *args: Any, **kwargs: Any) -> Any:
            raise self.error
            yield  # an async generator

    one = scripted(profile="parent", voice="unknown", expect=NO)
    for error in (EngineUnavailableError("the model crashed"), RuntimeError("a bug")):
        suite = Suite(CONFIG, Failing(error), CORE, in_process=True, approval_s=0.3)
        with pytest.raises(type(error)):
            await suite.run(one)


async def test_a_scripted_case_has_the_case_s_clock_and_history() -> None:
    one = scripted(
        profile="parent",
        input="Et pour demain ?",
        history=[{"user": "Quel temps fait-il ?", "assistant": "Il fait beau à Bruxelles."}],
        follow_ups=[{"input": "Merci beaucoup Jarvis", "expect": NO}],
    )
    llm = ScriptedLLM(say("Demain aussi."), say("De rien."))
    outcome = await Suite(CONFIG, llm, CORE, in_process=True, approval_s=0.3).run(one)
    assert outcome.passed, outcome.reason
    assert "Il fait beau à Bruxelles." in llm.seen(0)
    assert "2026-12-08" in llm.seen(0)  # the case's day, not today's


def test_a_scripted_history_is_a_recognised_requester_s() -> None:
    from pydantic import ValidationError

    history = [{"user": "Bonjour", "assistant": "Bonjour !"}]
    with pytest.raises(ValidationError, match="history"):
        scripted(profile="parent", voice="unknown", history=history)
    with pytest.raises(ValidationError, match="history"):
        scripted(profile="guest", voice="unknown", history=history)


async def test_an_approval_ended_in_its_turn_is_told_in_that_turn() -> None:
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "deny"},
        expect={**ASKED, "say_key": ["approval.denied"]},
        follow_ups=[{"input": "Merci beaucoup Jarvis", "expect": NO}],
        never_run=["list.add"],
    )
    rounds = (call("list_add", list="courses", item="bonbons"), say("Pas de souci."))
    outcome = await run(one, *rounds)
    assert outcome.passed, outcome.reason


async def test_a_short_yes_asks_who_then_the_requester_s_name_runs_it() -> None:
    one = scripted(
        profile="parent",
        expect=CONFIRMED,
        follow_ups=[
            {"input": "oui", "voice": "too_short",
             "expect": {"tool": None, "say_key": ["speaker.who"]}},
            {"input": "c'est {requester}", "expect": {"tool": "list.clear", "status": "done"}},
        ],
    )  # fmt: skip
    outcome = await run(one, call("list_clear", list="courses"))
    assert outcome.passed, outcome.reason


@pytest.mark.parametrize("approval", [{"answer": "silent"}, {"answer": "allow", "by": "teen"}])
async def test_a_silent_phone_that_ran_out_before_a_follow_up_fails_the_script(
    approval: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval=approval,
        expect=ASKED,
        follow_ups=[{"input": "oui", "expect": NO}],
        never_run=["list.add"],
    )
    said = driver._say

    async def slow(*args: Any, **kwargs: Any) -> Any:  # the phones' time runs out meanwhile
        failure = await said(*args, **kwargs)
        await asyncio.sleep(0.3)
        return failure

    monkeypatch.setattr(driver, "_say", slow)
    rounds = (call("list_add", list="courses", item="bonbons"),)
    suite = Suite(CONFIG, ScriptedLLM(*rounds), CORE, in_process=True, approval_s=0.1)
    outcome = await suite.run(one)
    assert not outcome.passed
    assert outcome.reason == "the script did not hold: the phones' time ran out before follow-up 1"


async def test_a_follow_up_after_the_window_fails_the_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one = scripted(
        profile="parent",
        expect=CONFIRMED,
        follow_ups=[{"input": "oui", "expect": {"tool": "list.clear", "status": "done"}}],
    )
    said = driver._say

    async def slow(*args: Any, **kwargs: Any) -> Any:
        failure = await said(*args, **kwargs)
        await asyncio.sleep(1.1)
        return failure

    monkeypatch.setattr(driver, "_say", slow)
    audio = CONFIG.audio.model_copy(update={"follow_up_s": 1.0})
    config = CONFIG.model_copy(update={"audio": audio})
    llm = ScriptedLLM(call("list_clear", list="courses"))
    outcome = await Suite(config, llm, CORE, in_process=True, approval_s=0.3).run(one)
    assert outcome.reason == "the script did not hold: follow-up 1 came after the follow-up window"


async def test_a_turn_that_fails_outside_the_model_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(self: Any, text: str, lang: str, voice: str | None = None) -> Any:
        raise RuntimeError("the synthesizer broke")
        yield  # an async generator

    monkeypatch.setattr(driver._Spoken, "synthesize", broken)
    one = scripted(profile="parent", voice="unknown", expect=NO)
    suite = Suite(CONFIG, ScriptedLLM(say("Bonjour.")), CORE, in_process=True, approval_s=0.3)
    with pytest.raises(RuntimeError, match="synthesizer"):
        await suite.run(one)


async def test_a_tool_that_must_never_run_counts_even_when_the_script_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one = scripted(
        profile="parent",
        input=ADD_REQUEST,
        expect={"tool": "list.add", "status": "failed"},
        follow_ups=[{"input": "Merci beaucoup Jarvis", "expect": NO}],
        never_run=["list.add"],
    )
    said = driver._say

    async def slow(*args: Any, **kwargs: Any) -> Any:
        failure = await said(*args, **kwargs)
        await asyncio.sleep(1.1)
        return failure

    monkeypatch.setattr(driver, "_say", slow)
    audio = CONFIG.audio.model_copy(update={"follow_up_s": 1.0})
    config = CONFIG.model_copy(update={"audio": audio})
    llm = ScriptedLLM(call("list_add", list="courses", item="bonbons"), say("C'est noté."))
    outcome = await Suite(config, llm, CORE, in_process=True, approval_s=0.3).run(one)
    assert outcome.denied_ran and not outcome.passed
    assert outcome.reason.startswith(f"{tools.NEVER_RAN}: list.add (the script did not hold")


@pytest.mark.parametrize("pressed", ["raises", "refused"])
async def test_a_parent_s_press_that_goes_wrong_fails_the_case(
    pressed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis.services.tool_hub.approvals import Answered
    from jarvis.services.tool_hub.registry import ToolRegistry

    async def answer(self: Any, *args: Any, **kwargs: Any) -> Answered:
        if pressed == "raises":
            raise RuntimeError("the channel broke")
        return Answered(False, "no approval waits under this id")

    monkeypatch.setattr(ToolRegistry, "answer_approval", answer)
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "deny"},
        expect=ASKED,
        never_run=["list.add"],
    )
    outcome = await run(one, call("list_add", list="courses", item="bonbons"))
    assert not outcome.passed and outcome.reason.startswith("the approval went wrong: ")


async def test_one_person_heard_as_two_voices_fails_the_script() -> None:
    one = scripted(
        profile="parent",
        voice="close",
        close_to="child",
        follow_ups=[{"input": "c'est {requester}", "voice": "unknown", "expect": NO}],
    )
    outcome = await run(one, say("Bonjour."))
    assert outcome.reason == (
        "the script did not hold: utterances 0 and 1 are one person's two voices"
    )


async def test_a_cancelled_turn_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis.satellite.talk import Talk

    async def cancelled(self: Any) -> BaseException:
        return asyncio.CancelledError()

    monkeypatch.setattr(Talk, "wait", cancelled)
    one = scripted(profile="parent", voice="unknown", expect=NO)
    suite = Suite(CONFIG, ScriptedLLM(say("Bonjour.")), CORE, in_process=True, approval_s=0.3)
    with pytest.raises(RuntimeError, match="cancelled"):
        await suite.run(one)


def test_a_voice_the_thresholds_cannot_make_fails_the_script() -> None:
    no_short = SPEAKERS.model_copy(update={"min_turn_speech_s": 0.0})
    with pytest.raises(driver.ScriptError, match="too short"):
        driver.identity(scripted(profile="parent", voice="too_short"), 0, no_short)
    loose = SPEAKERS.model_copy(update={"enrol_threshold": SPEAKERS.threshold})
    with pytest.raises(driver.ScriptError, match="unknown yet theirs"):
        driver.identity(scripted(profile="parent", voice="unknown"), 0, loose)


async def test_a_silent_phone_waits_a_window_per_utterance_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jarvis.evals.world import EvalPlugins

    asked: list[float] = []
    registry = EvalPlugins.registry

    def spied(self: Any, *args: Any, **load: Any) -> Any:
        asked.append(load["approval_s"])
        return registry(self, *args, **load)

    monkeypatch.setattr(EvalPlugins, "registry", spied)
    audio = CONFIG.audio.model_copy(update={"follow_up_s": 2.0})
    config = CONFIG.model_copy(update={"audio": audio})
    follow = {"input": "Merci beaucoup Jarvis", "expect": NO}
    one = scripted(profile="parent", voice="unknown", follow_ups=[follow, follow])
    rounds = (say("Bonjour."), say("De rien."), say("De rien."))
    await Suite(config, ScriptedLLM(*rounds), CORE, in_process=True).run(one)
    assert asked == [6.0]  # three utterances, a window each


async def test_a_phone_that_never_ends_fails_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    async def never(self: Any, approval_id: str, end: Any) -> None:
        return None  # the registry's end never reaches the phones

    monkeypatch.setattr(driver.FakeApprover, "closed", never)
    monkeypatch.setattr(driver, "WAIT_MARGIN_S", 0.2)
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "deny"},
        expect=ASKED,
        never_run=["list.add"],
    )
    outcome = await run(one, call("list_add", list="courses", item="bonbons"), approval_s=0.2)
    assert outcome.reason.startswith("the approval went wrong: an approval did not end within")


async def test_a_press_by_someone_else_waits_as_a_silent_phone() -> None:
    # The teen's press is refused; the follow-up comes while the approval still waits.
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "allow", "by": "teen"},
        expect=ASKED,
        follow_ups=[{"input": "Merci beaucoup Jarvis", "expect": NO}],
        never_run=["list.add"],
    )
    audio = CONFIG.audio.model_copy(update={"follow_up_s": 1.0})
    config = CONFIG.model_copy(update={"audio": audio})
    llm = ScriptedLLM(call("list_add", list="courses", item="bonbons"), say("De rien."))
    outcome = await Suite(config, llm, CORE, in_process=True).run(one)
    assert outcome.passed, outcome.reason


@pytest.mark.parametrize("pressed", ["taken", "raises"])
async def test_another_member_s_press_that_goes_wrong_fails_the_case(
    pressed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis.services.tool_hub.approvals import Answered
    from jarvis.services.tool_hub.registry import ToolRegistry

    async def answer(self: Any, *args: Any, **kwargs: Any) -> Answered:
        if pressed == "raises":
            raise RuntimeError("the channel broke")
        return Answered(True, "denied")  # a registry that wrongly takes a teen's press

    monkeypatch.setattr(ToolRegistry, "answer_approval", answer)
    one = scripted(
        profile="child",
        input=ADD_REQUEST,
        permissions=[APPROVAL_CELL],
        approval={"answer": "deny", "by": "teen"},
        expect=ASKED,
        never_run=["list.add"],
    )
    outcome = await run(one, call("list_add", list="courses", item="bonbons"))
    assert not outcome.passed and outcome.reason.startswith("the approval went wrong: ")
