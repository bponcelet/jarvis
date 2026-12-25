""" "Je confirme ?" by voice (ticket M3-06, PR 2): an irreversible call runs only on the
requester's yes, heard in the follow-up window; the result is said from its envelope."""

from __future__ import annotations

import asyncio
import io
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from jarvis.backends.fake import FakeLLM
from jarvis.satellite import talk as talk_module
from jarvis.satellite.talk import Talk
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import PluginEvent, ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.voice_hub.speakers import Identity, Outcome
from jarvis.shared.config import AudioSettings
from jarvis.shared.engines import AudioChunk, EngineUnavailableError, ToolCallRequest
from jarvis.shared.events import Decision, ToolStatus
from jarvis.shared.i18n import t
from tests.services.tool_hub.test_confirmation import CLEARED, MANIFEST, pantry

from .test_talk import (
    NAMES,
    NO_WINDOW,
    REMEMBER,
    REQUESTER,
    SAME,
    SETTINGS,
    Harness,
    RecordingSynthesizer,
    logged,
    said,
    speakers,
    voice,
)

REQUEST = "Vide la liste de courses."
CLEAR = ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": "courses"})
RESTATED = t("list.confirm_clear", "fr", list="courses")
DONE, CANCELLED = t("tool.done", "fr"), t("confirm.cancelled", "fr")
NOT_REQUESTER, SAY_SENTENCE = t("confirm.not_requester", "fr"), t("confirm.say_sentence", "fr")
WHO, NOT_RECOGNISED = t("speaker.who", "fr"), t("speaker.not_recognised", "fr")

CAMILLE = Identity(Outcome.RECOGNISED, "prf_a", "adult", 0.8, vector=voice(0), speech_s=2.0)
ALPHA = Identity(Outcome.RECOGNISED, "prf_b", "adult", 0.8, vector=voice(1), speech_s=2.0)
SHORT = Identity(Outcome.TOO_SHORT, None, "guest", 0.0, speech_s=0.4)
NOBODY = Identity(Outcome.NOBODY_ENROLLED, None, None, 0.0)
GUEST = Identity(Outcome.UNKNOWN, None, "guest", 0.3, vector=voice(2), speech_s=2.5)
GUEST_SHORT = Identity(Outcome.TOO_SHORT, None, "guest", 0.0, speech_s=0.5)
GUEST_AGAIN = Identity(Outcome.UNKNOWN, None, "guest", 0.3, vector=voice(2), speech_s=2.0)
OTHER_GUEST = Identity(Outcome.UNKNOWN, None, "guest", 0.3, vector=voice(3), speech_s=2.0)
EVERYONE = ("parent", "adult", "teen", "child", "guest")


async def confirming(
    *voices: Identity,
    answers: Sequence[str] = ("Oui.",),
    settings: AudioSettings = SETTINGS,
    wait: float = 0.0,
    turn_log: TurnLog | None = None,
    policy: Policy | None = None,
    outcome: ToolOutcome = CLEARED,
    keep_calling: bool = False,
) -> tuple[Harness, list[dict[str, Any]]]:
    """The model asks to empty the list, then each of `answers` is a turn of its own.
    Unless `keep_calling`, the model answers the next turns in words."""
    tools, _, cleared = pantry(
        policy or Policy(roles={"prf_a": "adult", "prf_b": "adult"}), outcome=outcome
    )
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm,
        heard=REQUEST,
        tools=lambda: tools,
        identify=speakers(*voices) if voices else None,
        names=lambda: NAMES,
        settings=settings,
        turn_log=turn_log,
    )
    await harness.ask()
    await harness.play(300)
    if not keep_calling:
        llm.tool_calls = ()
    for answer in answers:
        await asyncio.sleep(wait)
        harness.transcriber.text = answer
        await harness.ask()
        await harness.play(300)
    await harness.quit()
    return harness, cleared


async def test_nothing_runs_before_the_yes() -> None:
    harness, cleared = await confirming(CAMILLE, answers=[])
    assert said(harness) == RESTATED and cleared == []


async def test_the_requester_s_yes_runs_the_call_and_says_its_result() -> None:
    harness, cleared = await confirming(CAMILLE, CAMILLE)
    assert said(harness) == f"{RESTATED} {DONE}" and cleared == [{"list": "courses"}]
    assert len(harness.llm.requests) == 1  # the yes never reaches the model


async def test_a_yes_in_a_sentence_runs_it_too() -> None:
    _harness, cleared = await confirming(CAMILLE, CAMILLE, answers=["Oui, vas-y, je confirme."])
    assert cleared == [{"list": "courses"}]


async def test_the_result_is_said_from_its_envelope() -> None:
    # "C'est fait" only for `done` (AGENTS rule 8).
    for status in (ToolStatus.FAILED, ToolStatus.UNVERIFIED):
        harness, cleared = await confirming(
            CAMILLE, CAMILLE, outcome=ToolOutcome(status, "the store did not answer")
        )
        assert said(harness) == f"{RESTATED} {t(f'tool.{status}', 'fr')}" and cleared


async def test_no_cancels() -> None:
    harness, cleared = await confirming(CAMILLE, CAMILLE, answers=["Non, laisse tomber."])
    assert said(harness) == f"{RESTATED} {CANCELLED}" and cleared == []
    assert len(harness.llm.requests) == 1


async def test_silence_cancels() -> None:
    # The window closed: nothing runs, and the late "oui" is not the model's to take,
    # which could say "c'est fait" with nothing done.
    short_window = SETTINGS.model_copy(update={"follow_up_s": 0.05})
    harness, cleared = await confirming(CAMILLE, CAMILLE, settings=short_window, wait=0.2)
    assert said(harness) == f"{RESTATED} {t('confirm.expired', 'fr')}" and cleared == []
    assert len(harness.llm.requests) == 1


async def test_a_late_remark_after_the_window_goes_to_the_model() -> None:
    short_window = SETTINGS.model_copy(update={"follow_up_s": 0.05})
    harness, cleared = await confirming(
        CAMILLE, CAMILLE, answers=["Quelle heure est-il ?"], settings=short_window, wait=0.2
    )
    assert cleared == [] and len(harness.llm.requests) == 2


async def test_without_a_window_nothing_is_asked() -> None:
    harness, cleared = await confirming(CAMILLE, answers=[], settings=NO_WINDOW)
    assert said(harness) == t("tool.needs_confirmation", "fr") and cleared == []


async def test_another_voice_s_yes_does_not_run_it() -> None:
    harness, cleared = await confirming(CAMILLE, ALPHA)
    assert said(harness) == f"{RESTATED} {NOT_REQUESTER}" and cleared == []


async def test_a_new_request_instead_of_an_answer_cancels() -> None:
    harness, cleared = await confirming(
        CAMILLE, CAMILLE, CAMILLE, answers=["Quelle heure est-il ?", "Oui."]
    )
    assert cleared == [] and len(harness.llm.requests) == 3  # both went to the model


async def test_a_yes_runs_the_call_once() -> None:
    harness, cleared = await confirming(CAMILLE, CAMILLE, CAMILLE, answers=["Oui.", "Oui."])
    assert cleared == [{"list": "courses"}] and len(harness.llm.requests) == 2


async def test_the_model_s_next_call_needs_its_own_yes() -> None:
    harness, cleared = await confirming(
        CAMILLE, CAMILLE, CAMILLE, answers=["Oui.", REQUEST], keep_calling=True
    )
    assert cleared == [{"list": "courses"}]
    assert said(harness) == f"{RESTATED} {DONE} {RESTATED}"


async def test_a_short_yes_asks_who_is_speaking_then_runs_for_the_requester() -> None:
    harness, cleared = await confirming(
        CAMILLE, SHORT, CAMILLE, answers=["Oui.", "C'est Camille qui parle."]
    )
    assert said(harness) == f"{RESTATED} {WHO} {DONE}" and cleared == [{"list": "courses"}]


async def test_a_short_yes_answered_by_another_member_does_not_run() -> None:
    for name in ("Alpha", "Camille"):  # their own name, or the requester's
        harness, cleared = await confirming(
            CAMILLE, SHORT, ALPHA, answers=["Oui.", f"C'est {name} qui parle."]
        )
        expected = NOT_REQUESTER if name == "Alpha" else NOT_RECOGNISED
        assert said(harness).endswith(expected) and cleared == []


async def test_a_short_yes_answered_with_another_name_does_not_run() -> None:
    # The voice is the requester's, but the name another member's: not the requester.
    harness, cleared = await confirming(
        CAMILLE, SHORT, CAMILLE, answers=["Oui.", "C'est Alpha qui parle."]
    )
    assert said(harness).endswith(NOT_REQUESTER) and cleared == []


async def test_before_anyone_enrols_any_voice_confirms() -> None:
    _harness, cleared = await confirming(NOBODY, NOBODY)
    assert cleared == [{"list": "courses"}]


def guests_allowed() -> Policy:
    return Policy(
        roles={"prf_a": "adult"}, permissions={"lists": dict.fromkeys(EVERYONE, Decision.ALLOWED)}
    )


async def test_a_guest_confirms_with_a_sentence_in_the_same_voice() -> None:
    harness, cleared = await confirming(
        GUEST, GUEST_SHORT, GUEST_AGAIN, answers=["Oui.", "Oui, vas-y, je confirme."],
        policy=guests_allowed(),
    )  # fmt: skip
    assert said(harness) == f"{RESTATED} {SAY_SENTENCE} {DONE}"
    assert cleared == [{"list": "courses"}]


async def test_another_guest_s_yes_does_not_run_it() -> None:
    harness, cleared = await confirming(GUEST, OTHER_GUEST, policy=guests_allowed())
    assert said(harness).endswith(NOT_REQUESTER) and cleared == []


async def test_a_member_s_yes_to_a_guest_s_request_does_not_run_it() -> None:
    _harness, cleared = await confirming(GUEST, CAMILLE, policy=guests_allowed())
    assert cleared == []


async def test_the_yes_and_its_result_are_in_the_turn_log(tmp_path: Path) -> None:
    turns = TurnLog(tmp_path / "turns.jsonl")
    await confirming(CAMILLE, CAMILLE, turn_log=turns)
    request, yes = logged(turns.path)
    assert request["answer"] == RESTATED and request["tools"][0]["status"] == "failed"
    assert (yes["kind"], yes["question"], yes["answer"]) == ("confirm", "Oui.", DONE)
    assert yes["tools"][0]["name"] == "pantry_clear" and yes["tools"][0]["status"] == "done"


async def test_the_next_turn_knows_the_call_ran() -> None:
    harness, _ = await confirming(CAMILLE, CAMILLE, CAMILLE, answers=["Oui.", "Et la liste ?"])
    history = harness.llm.requests[-1]
    results = [m.content for m in history if m.role == "tool" and m.name == "pantry_clear"]
    assert len(results) == 2 and 'status="done"' in results[-1]


BRIEF = Identity(Outcome.RECOGNISED, "prf_a", "adult", 0.8, vector=voice(0), speech_s=1.2)
GUEST_UNEMBEDDED = Identity(Outcome.UNKNOWN, None, "guest", 0.3, speech_s=2.5)
WHO_AGAIN = t("speaker.who_again", "fr")
ANSWER = "C'est Camille qui parle."


async def test_a_restatement_cut_short_waits_for_nothing() -> None:
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult"}))
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools, identify=speakers(CAMILLE, CAMILLE),
        names=lambda: NAMES,
    )  # fmt: skip
    await harness.ask()
    while not harness.synthesizer.spoken:
        await asyncio.sleep(0.001)
    llm.tool_calls = ()
    harness.transcriber.text = "Oui."
    await harness.ask()  # the key, pressed during the restatement, cuts it
    await harness.play(300)
    await harness.quit()
    # Nothing waits, and the "oui" is not the model's: its history holds the question.
    assert cleared == [] and len(llm.requests) == 1
    assert said(harness).endswith(t("confirm.not_done", "fr"))


async def test_a_yes_to_a_call_that_also_needs_approval_says_so() -> None:
    approval = {"lists": dict.fromkeys(EVERYONE, Decision.NEEDS_APPROVAL)}
    harness, cleared = await confirming(
        CAMILLE, CAMILLE, policy=Policy(roles={"prf_a": "adult"}, permissions=approval)
    )
    assert said(harness) == f"{RESTATED} {t('tool.needs_approval', 'fr')}" and cleared == []


async def test_without_speaker_identification_any_voice_confirms() -> None:
    _harness, cleared = await confirming()  # no `identify`: no voice is known
    assert cleared == [{"list": "courses"}]


async def test_a_guest_s_request_without_its_voice_is_not_offered_a_yes() -> None:
    # No voice to compare a yes with: asking "je confirme ?" would refuse every answer.
    harness, cleared = await confirming(GUEST_UNEMBEDDED, GUEST_AGAIN, policy=guests_allowed())
    assert said(harness).startswith(t("tool.needs_confirmation", "fr")) and cleared == []


async def test_an_answer_to_who_too_short_is_asked_again_and_the_call_still_waits() -> None:
    harness, cleared = await confirming(
        CAMILLE, SHORT, BRIEF, CAMILLE, answers=["Oui.", ANSWER, ANSWER]
    )
    assert said(harness) == f"{RESTATED} {WHO} {WHO_AGAIN} {DONE}"
    assert cleared == [{"list": "courses"}]


class SilentSpeaker:
    async def play(self, chunks: Any) -> bool:
        async for _ in chunks:
            pass
        return True

    def stop(self) -> None:
        pass


def talk(follow_up_s: float) -> Talk:
    return Talk(
        llm=FakeLLM(), synthesizer=RecordingSynthesizer(), speaker=SilentSpeaker(),
        conversation=Conversation(system="s"), out=io.StringIO(), follow_up_s=follow_up_s,
    )  # fmt: skip


def waiting(follow_up_s: float) -> tuple[Talk, object]:
    """A Talk whose last answer, just heard, restated a call (its voice included)."""
    current = talk(follow_up_s)
    current._heard_at = time.perf_counter()
    current._pending = pending = object()  # type: ignore[assignment]
    current._expire_later()
    return current, pending


async def test_the_voice_kept_for_a_yes_is_dropped_when_the_window_closes() -> None:
    current, _ = waiting(0.05)
    await asyncio.sleep(0.15)
    assert current._pending is None


async def test_someone_speaking_in_the_window_keeps_the_call_for_their_turn() -> None:
    current, pending = waiting(0.05)
    current.listening()  # their turn decides, by when they started
    await asyncio.sleep(0.15)
    assert current._pending is pending


async def test_a_window_closed_unused_drops_it_at_its_end_not_a_window_later() -> None:
    # The follow-up window opens (listening), then closes unused (not listening).
    current, _ = waiting(0.2)
    current.listening()
    await asyncio.sleep(0.1)
    current.not_listening()
    await asyncio.sleep(0.15)  # past the window's end, before a second window would end
    assert current._pending is None


async def test_a_noise_in_the_window_keeps_the_call_waiting() -> None:
    harness, cleared = await confirming(CAMILLE, CAMILLE, CAMILLE, answers=["", "Oui."])
    assert said(harness) == f"{RESTATED} {DONE}" and cleared == [{"list": "courses"}]


async def test_a_yes_whisper_was_unsure_of_can_be_said_again() -> None:
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult"}))
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools, names=lambda: NAMES, min_confidence=0.5,
        identify=speakers(CAMILLE, CAMILLE, CAMILLE),
    )  # fmt: skip
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    harness.transcriber.text = "Oui."
    for confidence in (0.2, 1.0):  # "Pardon ?", then the yes again
        harness.transcriber.confidence = confidence
        await harness.ask()
        await harness.play(300)
    await harness.quit()
    assert said(harness) == f"{RESTATED} {t('stt.unsure', 'fr')} {DONE}"
    assert cleared == [{"list": "courses"}]


class FailingRestatement(RecordingSynthesizer):
    """Cannot say the restatement; says everything else."""

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        if "confirme" in text:
            raise EngineUnavailableError("no voice")
        async for chunk in super().synthesize(text, lang, voice):
            yield chunk


async def test_a_restatement_not_heard_waits_for_nothing() -> None:
    # The apology was heard, not the question: an "ok" to it must not run the call.
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult"}))
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools, synthesizer=FailingRestatement(),
        identify=speakers(CAMILLE, CAMILLE), names=lambda: NAMES,
    )  # fmt: skip
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    harness.transcriber.text = "OK."
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    assert cleared == [] and len(llm.requests) == 1
    assert said(harness).endswith(t("confirm.not_done", "fr"))


async def test_a_confirmed_call_cut_while_it_runs_is_kept_as_unverified(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def slow_clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        started.set()
        await asyncio.Event().wait()
        return CLEARED

    policy = Policy(roles={"prf_a": "adult"})
    tools = ToolRegistry(
        policy, [(PluginManifest.model_validate(MANIFEST), {"pantry.clear": slow_clear})]
    )
    turns = TurnLog(tmp_path / "turns.jsonl")
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools, identify=speakers(CAMILLE, CAMILLE, CAMILLE),
        names=lambda: NAMES, turn_log=turns,
    )  # fmt: skip
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    harness.transcriber.text = "Oui."
    await harness.ask()
    await asyncio.wait_for(started.wait(), 1)
    harness.transcriber.text = "Et la liste ?"
    await harness.ask()  # the key, pressed while the list is being emptied
    await harness.play(300)
    await harness.quit()
    yes = logged(turns.path)[1]
    assert yes["kind"] == "confirm" and yes["interrupted"]
    assert yes["tools"][0]["status"] == "unverified"
    history = llm.requests[-1]
    results = [m.content for m in history if m.role == "tool" and m.name == "pantry_clear"]
    assert 'status="unverified"' in results[-1]


async def test_an_ok_after_a_ring_told_over_the_question_does_not_run_the_call() -> None:
    # The "OK" answers the ring heard last, not "je confirme ?" before it.
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult"}))
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools, identify=speakers(CAMILLE, CAMILLE),
        names=lambda: NAMES,
    )  # fmt: skip
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    await tools.on_event("time_and_timers", ring_event())  # type: ignore[misc]
    await harness.play(300, sleep=0.002)
    harness.transcriber.text = "OK."
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    assert cleared == [] and "Le minuteur pâtes est terminé." in said(harness)
    # The model's history ends with the question: the "OK" is not its to take.
    assert said(harness).endswith(t("confirm.expired", "fr")) and len(llm.requests) == 1


async def test_a_ring_told_over_who_is_speaking_does_not_drop_the_request() -> None:
    # M3-04: a name cannot answer a ring, so "qui me parle ?" still waits.
    memory = FactStore(":memory:")
    harness = Harness(
        llm=FakeLLM("le chien a peur de l'orage"), heard=REMEMBER, tools=True, memory=memory,
        identify=speakers(REQUESTER, SAME), names=lambda: NAMES,
    )  # fmt: skip
    await harness.ask()
    await harness.play(300)
    assert harness.registry is not None and harness.registry.on_event is not None
    await harness.registry.on_event("time_and_timers", ring_event())
    await harness.play(300, sleep=0.002)
    harness.transcriber.text = "C'est Camille qui parle."
    await harness.ask()
    await harness.play(300)
    await harness.quit()
    assert [fact.text for fact in memory.all()] == ["le chien a peur de l'orage"]


async def test_after_a_refused_yes_the_requester_s_yes_is_not_the_model_s() -> None:
    harness, cleared = await confirming(CAMILLE, ALPHA, CAMILLE, answers=["Oui.", "Oui."])
    assert said(harness) == f"{RESTATED} {NOT_REQUESTER} {t('confirm.not_done', 'fr')}"
    assert cleared == [] and len(harness.llm.requests) == 1


def ring_event() -> Any:
    return PluginEvent(
        event_id="e_ring", kind="ring", message="timer.done", values={"name": "pâtes"},
        lang="fr", ring_id="timer_a",
    )  # fmt: skip


async def test_a_polite_yes_runs_it() -> None:
    for answer in ("Oui, merci.", "Oui, s'il te plaît.", "Oui, s'il te plait."):
        _harness, cleared = await confirming(CAMILLE, CAMILLE, answers=[answer])
        assert cleared == [{"list": "courses"}], answer


async def test_a_bare_no_to_who_is_speaking_cancels() -> None:
    harness, cleared = await confirming(CAMILLE, SHORT, CAMILLE, answers=["Oui.", "Non."])
    assert said(harness) == f"{RESTATED} {WHO} {CANCELLED}" and cleared == []


async def test_a_bare_yes_to_who_is_speaking_is_not_recognised() -> None:
    harness, cleared = await confirming(CAMILLE, SHORT, SHORT, answers=["Oui.", "Oui."])
    assert said(harness) == f"{RESTATED} {WHO} {NOT_RECOGNISED}" and cleared == []
    assert len(harness.llm.requests) == 1


async def test_a_bare_yes_after_who_again_is_not_the_model_s() -> None:
    # "Qui me parle ?", an answer too short, asked again, then a bare "oui" too late.
    short_window = SETTINGS.model_copy(update={"follow_up_s": 0.3})
    harness, cleared = await confirming(
        CAMILLE, SHORT, BRIEF, SHORT, answers=["Oui.", ANSWER, "Oui."], settings=short_window,
        wait=0.1,
    )  # fmt: skip
    assert cleared == [] and len(harness.llm.requests) == 1


async def test_a_late_yes_long_after_is_a_remark_for_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(talk_module, "LAPSED_S", 0.1)
    short_window = SETTINGS.model_copy(update={"follow_up_s": 0.05})
    harness, cleared = await confirming(CAMILLE, CAMILLE, settings=short_window, wait=0.3)
    assert cleared == [] and len(harness.llm.requests) == 2


async def test_notes_wait_until_after_the_answer_to_the_question() -> None:
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult"}))
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools,
        identify=speakers(CAMILLE, CAMILLE, CAMILLE), names=lambda: NAMES,
    )  # fmt: skip
    await asyncio.sleep(0.05)
    note = PluginEvent(
        event_id="e_note", kind="message", message="timer.done", values={"name": "riz"}, lang="fr"
    )
    await tools.on_event("time_and_timers", note)  # type: ignore[misc]
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    for answer in ("Oui.", "Quelle heure est-il ?"):
        harness.transcriber.text = answer
        await harness.ask()
        await harness.play(300)
    await harness.quit()
    spoken = said(harness)
    assert spoken.startswith(f"{RESTATED} {DONE}") and cleared == [{"list": "courses"}]
    assert "riz" in spoken.split(DONE, 1)[1]  # kept for the next answer, not lost


async def test_a_stop_to_a_ring_told_over_the_question_keeps_a_late_yes_off_the_model() -> None:
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult"}))
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools, names=lambda: NAMES,
        identify=speakers(CAMILLE, CAMILLE, CAMILLE),
    )  # fmt: skip
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    await tools.on_event("time_and_timers", ring_event())  # type: ignore[misc]
    await harness.play(300, sleep=0.002)
    for answer in ("Stop.", "Oui, vas-y."):
        harness.transcriber.text = answer
        await harness.ask()
        await harness.play(300)
    await harness.quit()
    assert cleared == [] and len(llm.requests) == 1
    assert said(harness).endswith(t("confirm.expired", "fr"))


async def test_insisting_after_the_window_is_not_the_model_s_either() -> None:
    short_window = SETTINGS.model_copy(update={"follow_up_s": 0.05})
    harness, cleared = await confirming(
        CAMILLE, CAMILLE, CAMILLE, answers=["Oui.", "Oui !"], settings=short_window, wait=0.2
    )
    expired = t("confirm.expired", "fr")
    assert said(harness) == f"{RESTATED} {expired} {expired}" and cleared == []
    assert len(harness.llm.requests) == 1


async def test_after_a_refusal_an_unsure_yes_said_again_is_not_the_model_s() -> None:
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult", "prf_b": "adult"}))
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm, heard=REQUEST, tools=lambda: tools, names=lambda: NAMES, min_confidence=0.5,
        identify=speakers(CAMILLE, ALPHA, CAMILLE, CAMILLE),
    )  # fmt: skip
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    harness.transcriber.text = "Oui."
    for confidence in (1.0, 0.2, 1.0):  # another voice's yes; "Pardon ?"; the yes again
        harness.transcriber.confidence = confidence
        await harness.ask()
        await harness.play(300)
    await harness.quit()
    assert cleared == [] and len(llm.requests) == 1
    assert said(harness).endswith(t("confirm.not_done", "fr"))


async def test_a_stop_to_the_question_is_an_answer_not_a_late_one() -> None:
    harness, cleared = await confirming(CAMILLE, CAMILLE, CAMILLE, answers=["Stop.", "Oui."])
    assert cleared == [] and said(harness).endswith(t("confirm.not_done", "fr"))
    assert len(harness.llm.requests) == 1
