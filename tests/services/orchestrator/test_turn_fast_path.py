"""Requests answered without the model, through the registry (M2-04, M2-05)."""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn
from jarvis.services.policy.policy import DEFAULT_PERMISSIONS, Policy
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.engines import ChatMessage, LLMDelta, ToolSpec
from jarvis.shared.events import Decision, ToolStatus
from jarvis.shared.i18n import t

NOW = datetime(2026, 12, 8, 7, 5, tzinfo=UTC)  # 8:05 in Brussels


class Model:
    """Answers once; records that it was asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        self.asked.append(str(messages[-1].content))
        yield LLMDelta(text="Réponse du modèle.")
        yield LLMDelta(finish_reason="stop")


def registry(*, without: tuple[str, ...] = (), **policy: Any) -> ToolRegistry:
    config = JarvisConfig(llm=LLMSettings(model="m"))
    return ToolRegistry.load(
        PluginServices(config=config, clock=lambda: NOW),
        without=("memory", "weather", "web_search", *without),
        in_process=True,
        policy=Policy(**policy),
    )


async def ask(tools: ToolRegistry, question: str, lang: str = "fr") -> tuple[str, Turn, Model]:
    model = Model()
    turn = Turn(
        model,  # type: ignore[arg-type]
        Conversation(system="s"),
        registry=tools,
        conversation_id="c",
        assistant_name="Jarvis",
    )
    said = "".join([piece async for piece in turn.reply(question, lang)])
    return said.strip(), turn, model


async def test_a_timer_is_started_without_the_model() -> None:
    tools = registry()
    try:
        said, turn, model = await ask(
            tools, "Jarvis, mets un minuteur de dix minutes pour les pâtes."
        )
        assert model.asked == []
        assert said == "C'est parti pour 10 minutes, minuteur pâtes."
        assert turn.fast_intent == "timer.start"
        ((request, outcome),) = turn.calls
        assert request.name == "timer_start" and outcome.status is ToolStatus.DONE
        assert request.arguments == {"label": "pâtes", "minutes": 10}
    finally:
        await tools.aclose()


async def test_the_time_left_and_cancel_without_the_model() -> None:
    tools = registry()
    try:
        await ask(tools, "Mets un minuteur de dix minutes pour les pâtes.")
        said, turn, model = await ask(tools, "Il reste combien de temps ?")
        assert model.asked == [] and turn.fast_intent == "timer.list"
        assert said == "Il reste 10 minutes sur le minuteur pâtes."
        said, _, _ = await ask(tools, "Combien de temps reste-t-il sur le minuteur des œufs ?")
        assert said == "Je ne trouve pas de minuteur œufs."
        said, turn, _ = await ask(tools, "Annule le minuteur")  # the only one, named or not
        assert said == "Minuteur pâtes arrêté." and turn.fast_intent == "timer.cancel"
        said, _, _ = await ask(tools, "Quels minuteurs sont en cours ?")
        assert said == t("fast.no_timer", "fr")
    finally:
        await tools.aclose()


@pytest.mark.parametrize(
    ("question", "lang", "answer"),
    [("Quelle heure est-il ?", "fr", "Il est 8 h 05."), ("What time is it?", "en", "It's 8:05.")],
)
async def test_the_time_without_the_model(question: str, lang: str, answer: str) -> None:
    tools = registry()
    try:
        said, turn, model = await ask(tools, question, lang)
        assert (said, turn.fast_intent, model.asked) == (answer, "time.now", [])
    finally:
        await tools.aclose()


async def test_a_timer_refused_by_policy_is_not_started() -> None:
    denied = {"timers": {"parent": Decision.DENIED}}
    tools = registry(permissions={**DEFAULT_PERMISSIONS, **denied})
    try:
        said, turn, model = await ask(tools, "Mets un minuteur de dix minutes pour les pâtes.")
        assert model.asked == []
        ((_, outcome),) = turn.calls
        assert outcome.status is not ToolStatus.DONE
        assert "C'est parti" not in said
        assert said == (outcome.speech or t(f"tool.{outcome.status}", "fr"))
    finally:
        await tools.aclose()


async def test_without_the_timers_plugin_the_model_answers() -> None:
    tools = registry(without=("time_and_timers",))
    try:
        _, turn, model = await ask(tools, "Mets un minuteur de dix minutes pour les pâtes.")
        assert model.asked and turn.fast_intent is None and turn.calls == ()
    finally:
        await tools.aclose()


async def test_a_near_miss_goes_to_the_model() -> None:
    tools = registry()
    try:
        said, turn, _ = await ask(tools, "Mets un minuteur quand le four sera chaud.")
        assert said == "Réponse du modèle." and turn.fast_intent is None
    finally:
        await tools.aclose()


async def test_a_list_is_filled_and_read_without_the_model() -> None:
    tools = registry()
    try:
        said, turn, model = await ask(tools, "Jarvis, ajoute du lait à la liste de courses.")
        assert (said, turn.fast_intent, model.asked) == (
            "Ajouté à la liste courses : lait.",
            "list.add",
            [],
        )
        ((request, outcome),) = turn.calls
        assert request.name == "list_add" and outcome.status is ToolStatus.DONE
        await ask(tools, "Ajoute des œufs à la liste des courses.")
        said, turn, model = await ask(tools, "Qu'est-ce qu'il y a sur la liste de courses ?")
        assert (said, turn.fast_intent, model.asked) == (
            "Sur la liste courses : lait et œufs.",
            "list.read",
            [],
        )
    finally:
        await tools.aclose()


async def test_a_guest_adds_nothing_to_the_lists() -> None:
    tools = registry(roles={"p_guest": "guest"})
    try:
        model = Model()
        turn = Turn(
            model,  # type: ignore[arg-type]
            Conversation(system="s"),
            registry=tools,
            conversation_id="c",
            profile_id="p_guest",
            assistant_name="Jarvis",
        )
        said = "".join([p async for p in turn.reply("Ajoute du lait à la liste de courses.", "fr")])
        ((_, outcome),) = turn.calls
        assert outcome.status is not ToolStatus.DONE and model.asked == []
        assert said.strip() == t("tool.denied", "fr")
        said, turn, model = await ask(tools, "Qu'est-ce qu'il y a sur la liste de courses ?")
        assert said == "Réponse du modèle." and turn.fast_intent is None  # no list yet
    finally:
        await tools.aclose()


async def test_a_list_the_household_lacks_is_left_to_the_model() -> None:
    """Review of M2-05: a list that does not exist got "Je n'ai pas de liste…"."""
    tools = registry()
    try:
        said, turn, model = await ask(tools, "Qu'est-ce qu'il y a sur la liste des tâches ?")
        assert said == "Réponse du modèle." and len(model.asked) == 1
        assert turn.fast_intent is None and turn.calls == ()  # the read is forgotten
    finally:
        await tools.aclose()


async def test_an_action_done_in_silence_is_never_asked_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Second review of M2-05: only a forgotten read goes to the model; an action done
    without a word stays done, and the model is not asked to do it again."""
    tools = registry()
    try:
        run = tools.run

        async def silent(request: Any, **kw: Any) -> Any:
            tool, outcome = await run(request, **kw)
            return tool, dataclasses.replace(outcome, speech=None)

        monkeypatch.setattr(tools, "run", silent)
        said, turn, model = await ask(tools, "Mets un minuteur de dix minutes pour les pâtes.")
        assert model.asked == [] and said == ""
        assert turn.fast_intent == "timer.start" and len(turn.calls) == 1
    finally:
        await tools.aclose()
