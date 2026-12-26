"""A turn whose model calls an irreversible tool (ticket M3-06): Jarvis restates the call
and waits for the person's yes; the model is not asked again, and nothing runs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from jarvis.plugins import lists as lists_plugin
from jarvis.plugins import time_and_timers
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn
from jarvis.services.policy.policy import Policy
from jarvis.services.scheduler.timers import Timer, Timers
from jarvis.services.tool_hub.manifest import PLUGINS_DIR, PluginManifest, load_manifest
from jarvis.services.tool_hub.plugin import PluginServices, ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings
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


# --- The real lists plugin: `list.clear`, and the model claiming it (PR 3) --------------

CONFIG = JarvisConfig(llm=LLMSettings(model="m"))
NOT_CLEARED = t("list.not_cleared", "fr") + "\n"


class Home:
    """The lists plugin and the timers, as in a real session, sentence by sentence."""

    def __init__(self) -> None:
        self.timers = Timers(_no_ring, ring_interval_s=10, ring_timeout_s=300)
        services = PluginServices(config=CONFIG, timers=self.timers)
        self.lists = lists_plugin.create(services)
        plugins = [
            (load_manifest(PLUGINS_DIR / "lists" / "manifest.yaml"), self.lists),
            (
                load_manifest(PLUGINS_DIR / "time_and_timers" / "manifest.yaml"),
                time_and_timers.create(services),
            ),
        ]
        self.tools = ToolRegistry(Policy(), plugins)

    def turn(self, llm: ScriptedLLM) -> Turn:
        return Turn(
            llm,
            Conversation(system="s"),
            registry=self.tools,
            conversation_id="c",
            memory=FactStore(":memory:"),
            confirm=True,
        )

    async def add(self, item: str, name: str = "courses") -> None:
        context = ToolContext("call_0", "c", None, "fr")
        await self.lists["list.add"]({"list": name, "item": item}, context)

    async def items(self, name: str = "courses") -> list[str]:
        context = ToolContext("call_0", "c", None, "fr")
        found = await self.lists["list.read"]({"list": name}, context)
        return list(found.data["items"])


async def _no_ring(timer: Timer) -> None:
    pass


@pytest.fixture
async def home() -> AsyncIterator[Home]:
    found = Home()
    yield found
    await found.timers.close()


def clearing(name: str, before: str = "") -> list[LLMDelta]:
    request = ToolCallRequest(id="c0", name="list_clear", arguments={"list": name})
    said_first = [LLMDelta(text=before)] if before else []
    return [*said_first, LLMDelta(tool_call=request), LLMDelta(finish_reason="tool_calls")]


async def test_list_clear_is_restated_with_the_list_s_own_name(home: Home) -> None:
    await home.add("lait")
    current = home.turn(ScriptedLLM(clearing("la liste de courses")))
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert spoken.strip() == RESTATED and current.awaiting is not None
    assert await home.items() == ["lait"]  # nothing ran


async def test_a_done_streamed_before_the_call_is_not_said(home: Home) -> None:
    # Acceptance criterion 1 (PR 3): "C'est fait, j'ai vidé la liste." comes before the
    # call; it is not said, and the call waits for its yes.
    await home.add("lait")
    llm = ScriptedLLM(clearing("courses", "C'est fait, j'ai vidé la liste de courses."))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert spoken.strip() == RESTATED and "C'est fait" not in current.answer
    assert current.awaiting is not None and await home.items() == ["lait"]


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Vide la liste de courses.", "J'ai vidé la liste de courses."),
        ("Vide la liste de courses.", "C'est fait."),
        # "Supprime" also asks to forget a fact: the list's message, not the memory's.
        ("Supprime la liste de courses.", "C'est fait, la liste a été supprimée."),
        ("Efface toute la liste.", "Voilà qui est fait."),
    ],
)
async def test_a_list_said_cleared_without_the_call_is_replaced_by_the_truth(
    home: Home, question: str, answer: str
) -> None:
    await home.add("lait")
    current = home.turn(ScriptedLLM(text(answer)))
    assert await said(current, question) == [NOT_CLEARED]
    assert await home.items() == ["lait"]


async def test_a_list_said_empty_after_reading_it_is_no_claim(home: Home) -> None:
    llm = ScriptedLLM(text("La liste de courses est vide."))
    current = home.turn(llm)
    assert await said(current, "Qu'y a-t-il sur la liste de courses ?") == [
        "La liste de courses est vide.\n"
    ]


async def test_a_list_that_does_not_exist_is_said_at_once_without_asking(home: Home) -> None:
    await home.add("lait")
    current = home.turn(ScriptedLLM(clearing("bricolage")))
    spoken = "".join(await said(current, "Vide la liste de bricolage."))
    assert spoken.strip() == t("list.no_such_list", "fr", list="bricolage")
    assert current.awaiting is None


async def test_a_timer_claimed_just_before_its_call_starts_it(home: Home) -> None:
    # The claim was cut and its call dropped: "Je n'ai rien programmé" for a timer that
    # the model was starting. Now the claim is not said, and the call runs.
    request = ToolCallRequest(id="c0", name="timer_start", arguments={"minutes": 5})
    llm = ScriptedLLM(
        [LLMDelta(text="Très bien, je lance un minuteur."), LLMDelta(tool_call=request),
         LLMDelta(finish_reason="tool_calls")]
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(await said(current, "Lance un minuteur de 5 minutes."))
    assert "je lance un minuteur" not in spoken and t("timer.not_started", "fr") not in spoken
    assert spoken.strip() == t("timer.started_unnamed", "fr", duration="5 minutes")
    assert len(home.timers.every(None)) == 1
