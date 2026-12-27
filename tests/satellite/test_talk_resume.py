""" "Jarvis, reprends" by voice (ticket M3-07 PR 4): heard only while Jarvis is paused,
on the fast path after the voice is known; a parent's voice lifts the pause; a child, a
guest or an adult is refused; a voice not identified is asked "qui me parle ?", and the
pause is lifted only if the answer is a parent's voice."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jarvis.backends.fake import FakeLLM
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import PluginServices, ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.voice_hub.speakers import Identity, Outcome
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.i18n import t
from tests.services.tool_hub.test_confirmation import CLEARED, MANIFEST
from tests.services.tool_hub.test_control import Keeper

from .test_talk import FAST_RINGS, NAMES, Harness, logged, said, speakers, voice
from .test_talk_confirm import CLEAR
from .test_talk_halt import spoken, until

ROLES = {"prf_a": "parent", "prf_b": "child", "prf_c": "adult"}
PARENT = Identity(Outcome.RECOGNISED, "prf_a", "parent", 0.8, vector=voice(0), speech_s=2.0)
CHILD = Identity(Outcome.RECOGNISED, "prf_b", "child", 0.8, vector=voice(1), speech_s=2.0)
ADULT = Identity(Outcome.RECOGNISED, "prf_c", "adult", 0.8, vector=voice(2), speech_s=2.0)
STRANGER = Identity(Outcome.UNKNOWN, None, "guest", 0.3, vector=voice(0), speech_s=2.5)
SHORT = Identity(Outcome.TOO_SHORT, None, "guest", 0.0, speech_s=0.4)
UNAVAILABLE = Identity(Outcome.UNAVAILABLE, None, "guest", 0.0, speech_s=2.0)
CLOSE = Identity(
    Outcome.CLOSE, None, "child", 0.8, vector=voice(0), speech_s=2.0, close=("prf_a", "prf_b")
)
DONE, PARENT_ONLY = t("resume.done", "fr"), t("resume.parent_only", "fr")
NOT_DONE = t("confirm.not_done", "fr")
WHO, NOT_RECOGNISED = t("speaker.who", "fr"), t("speaker.not_recognised", "fr")


class View:
    """What Talk reads of the household's pause (`LivePause`)."""

    def __init__(self, keeper: Keeper) -> None:
        self.keeper = keeper

    def paused(self) -> bool:
        return getattr(self.keeper, "since", None) is not None

    def since(self) -> str | None:
        return getattr(self.keeper, "since", None)


def loading(keeper: Keeper) -> Any:
    def load() -> ToolRegistry:
        config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST_RINGS)
        services = PluginServices(config=config, memory=FactStore(":memory:"))
        policy = Policy(roles=ROLES)  # type: ignore[arg-type]
        return ToolRegistry.load(services, in_process=True, policy=policy, pause=keeper)

    return load


async def resuming(
    *voices: Identity,
    answers: tuple[str, ...] = (),
    paused: bool = True,
    turn_log: TurnLog | None = None,
) -> tuple[Harness, Keeper]:
    """Paused once Jarvis runs, then "Jarvis, reprends." and each of `answers`."""
    keeper = Keeper()
    harness = Harness(
        tools=loading(keeper),
        identify=speakers(*voices),
        names=lambda: NAMES,
        pause=View(keeper),
        turn_log=turn_log,
    )
    await harness.play(20, sleep=0.002)
    if paused:
        keeper.pause()
    for text in ("Jarvis, reprends.", *answers):
        harness.transcriber.text = text
        before = harness.printed.count("jarvis:")
        await harness.ask()
        await until(harness, lambda b=before: harness.printed.count("jarvis:") > b)  # type: ignore[misc]
        await harness.play(300)  # said to its end: "qui me parle ?" waits for its answer
    await harness.quit()
    return harness, keeper


async def test_a_parent_lifts_the_pause_without_the_model() -> None:
    harness, keeper = await resuming(PARENT)
    assert spoken(harness)[-1] == DONE and keeper.steps == ["pause", "resume"]
    assert harness.llm.requests == []


async def test_it_is_refused_to_a_child_and_to_an_adult() -> None:
    for voice_ in (CHILD, ADULT):
        harness, keeper = await resuming(voice_)
        assert spoken(harness)[-1] == PARENT_ONLY and "resume" not in keeper.steps
        assert harness.llm.requests == []


async def test_a_voice_not_recognised_is_asked_who_and_a_parent_s_answer_lifts_it() -> None:
    harness, keeper = await resuming(STRANGER, PARENT, answers=("C'est Camille.",))
    assert spoken(harness)[-2:] == [WHO, DONE] and keeper.steps == ["pause", "resume"]


async def test_a_guest_who_answers_with_a_child_s_voice_is_refused() -> None:
    harness, keeper = await resuming(SHORT, CHILD, answers=("C'est Alpha.",))
    assert spoken(harness)[-2:] == [WHO, PARENT_ONLY] and "resume" not in keeper.steps


async def test_a_short_reprends_answered_with_a_parent_s_name_but_not_voice_is_refused() -> None:
    harness, keeper = await resuming(SHORT, CHILD, answers=("C'est Camille.",))
    assert spoken(harness)[-2:] == [WHO, NOT_RECOGNISED] and "resume" not in keeper.steps


async def test_a_short_reprends_answered_with_a_parent_s_voice_lifts_it() -> None:
    harness, keeper = await resuming(SHORT, PARENT, answers=("C'est Camille.",))
    assert spoken(harness)[-2:] == [WHO, DONE] and keeper.steps == ["pause", "resume"]


async def test_reprends_while_not_paused_goes_to_the_model() -> None:
    harness, keeper = await resuming(PARENT, paused=False)
    assert len(harness.llm.requests) == 1 and keeper.steps == []


async def test_it_is_in_the_turn_log(tmp_path: Path) -> None:
    turns = tmp_path / "turns.jsonl"
    await resuming(PARENT, turn_log=TurnLog(turns))
    (line,) = [line for line in logged(turns) if line["kind"] == "resume"]
    assert line["answer"] == DONE and line["profile_id"] == "prf_a"
    assert [tool["name"] for tool in line["tools"]] == ["control.resume"]
    assert line["tools"][0]["status"] == "done"


async def test_a_voice_that_cannot_be_identified_is_not_told_it_is_no_parent() -> None:
    # Review of PR 4: identification failed (a speaker-model change): maybe a parent.
    harness, keeper = await resuming(UNAVAILABLE)
    assert spoken(harness)[-1] == NOT_RECOGNISED and "resume" not in keeper.steps


async def test_a_parent_close_to_a_child_is_asked_who_and_lifts_it() -> None:
    harness, keeper = await resuming(CLOSE, PARENT, answers=("C'est Camille.",))
    assert spoken(harness)[-2:] == [WHO, DONE] and keeper.steps == ["pause", "resume"]


async def lapsing(*voices: Identity, answers: tuple[str, ...]) -> tuple[Harness, Keeper, list[Any]]:
    """Paused, the model asks to empty the list (which waits for its yes), then each of
    `answers` is a turn of its own."""
    keeper = Keeper()
    keeper.pause()
    cleared: list[Any] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        cleared.append(arguments)
        return CLEARED

    policy = Policy(roles=ROLES)  # type: ignore[arg-type]
    plugin = (PluginManifest.model_validate(MANIFEST), {"pantry.clear": clear})
    tools = ToolRegistry(policy, [plugin], pause=keeper)
    llm = FakeLLM("Il est dix heures.", tool_calls=[CLEAR])
    harness = Harness(
        llm=llm,
        heard="Vide la liste de courses.",
        tools=lambda: tools,
        identify=speakers(*voices),
        names=lambda: NAMES,
        pause=View(keeper),
    )
    await harness.ask()
    await harness.play(300)
    llm.tool_calls = ()
    for text in answers:
        harness.transcriber.text = text
        await harness.ask()
        await harness.play(300)
    await harness.quit()
    return harness, keeper, cleared


async def test_reprends_instead_of_the_yes_drops_the_call() -> None:
    # The call waited for its yes: "reprends" is no yes, and a later "oui" runs nothing.
    harness, keeper, cleared = await lapsing(PARENT, PARENT, PARENT, answers=("Reprends.", "Oui."))
    assert cleared == [] and keeper.since is None
    assert spoken(harness)[-2:] == [DONE, NOT_DONE]  # lifted, then the late yes


async def test_reprends_answering_who_after_a_short_yes_drops_the_call_too() -> None:
    # PR 96: the call behind "qui me parle ?" (a short "oui") is dropped as well.
    harness, keeper, cleared = await lapsing(
        PARENT, SHORT, PARENT, PARENT, answers=("Oui.", "Reprends.", "Oui.")
    )
    assert WHO in said(harness) and cleared == [] and keeper.since is None
    assert spoken(harness)[-2:] == [DONE, NOT_DONE]  # lifted, then the late yes
