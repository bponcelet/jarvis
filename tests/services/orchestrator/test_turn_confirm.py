"""A turn whose model calls an irreversible tool (ticket M3-06): Jarvis restates the call
and waits for the person's yes; the model is not asked again, and nothing runs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from jarvis.plugins import lists as lists_plugin
from jarvis.plugins import memory as memory_plugin
from jarvis.plugins import reminders as reminders_plugin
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


async def test_a_call_written_as_text_then_made_is_restated_and_waits() -> None:
    # Asked again after a call written as text (M3-10), the real call still waits for
    # the person's yes.
    llm = ScriptedLLM(text("<call:pantry_clear/></call> La liste est vide."), clear("courses"))
    current, cleared = confirming(llm)
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert spoken.strip() == RESTATED and cleared == [] and current.awaiting is not None


async def test_reasoning_beside_a_call_waiting_for_its_yes_is_not_told_failed() -> None:
    thinking = "<thought Thinking Process: " + "the user wants the list emptied. " * 4
    llm = ScriptedLLM([LLMDelta(text=thinking), *clear("courses")])
    current, cleared = confirming(llm)
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert spoken.strip() == RESTATED and cleared == [] and current.awaiting is not None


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
    """The lists, the timers, the reminders and the memory, as in a real session, sentence
    by sentence."""

    def __init__(self) -> None:
        self.timers = Timers(_no_ring, ring_interval_s=10, ring_timeout_s=300)
        self.memory = FactStore(":memory:")
        services = PluginServices(config=CONFIG, timers=self.timers, memory=self.memory)
        self.lists = lists_plugin.create(services)
        plugins = [
            (load_manifest(PLUGINS_DIR / "lists" / "manifest.yaml"), self.lists),
            (
                load_manifest(PLUGINS_DIR / "time_and_timers" / "manifest.yaml"),
                time_and_timers.create(services),
            ),
            (
                load_manifest(PLUGINS_DIR / "memory" / "manifest.yaml"),
                memory_plugin.create(services),
            ),
            (
                load_manifest(PLUGINS_DIR / "reminders" / "manifest.yaml"),
                reminders_plugin.create(services),
            ),
        ]
        self.tools = ToolRegistry(Policy(), plugins)

    def turn(self, llm: ScriptedLLM, conversation: Conversation | None = None) -> Turn:
        return Turn(
            llm,
            conversation or Conversation(system="s"),
            registry=self.tools,
            conversation_id="c",
            memory=self.memory,
            confirm=True,
        )

    async def add(self, item: str, name: str = "courses") -> None:
        context = ToolContext("call_0", "c", None, "fr")
        await self.lists["list.add"]({"list": name, "item": item}, context)

    async def items(self, name: str = "courses") -> list[str]:
        context = ToolContext("call_0", "c", None, "fr")
        found = await self.lists["list.read"]({"list": name}, context)
        return list(found.data["items"])

    async def remove(self, item: str, name: str = "courses") -> None:
        context = ToolContext("call_0", "c", None, "fr")
        await self.lists["list.remove"]({"list": name, "item": item}, context)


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
        # Second review of M3-06 PR 3: broader requests, a passive with the list's name.
        ("Enlève tout de la liste de courses.", "J'ai vidé la liste de courses."),
        ("Vide-la.", "J'ai vidé la liste de courses."),
        ("Vide la liste de courses.", "La liste de courses a été vidée."),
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


PASTA = ToolCallRequest(id="c0", name="timer_start", arguments={"label": "pâtes", "minutes": 5})


async def test_a_timer_claimed_just_before_its_call_starts_it(home: Home) -> None:
    # The claim was cut and its call dropped: "Je n'ai rien programmé" for a timer that
    # the model was starting. Now the claim is not said, and the call runs.
    llm = ScriptedLLM(
        [LLMDelta(text="Très bien, je lance un minuteur."), LLMDelta(tool_call=PASTA),
         LLMDelta(finish_reason="tool_calls")]
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(await said(current, "Tu peux surveiller les pâtes pour moi ?"))
    assert current.fast_intent is None and len(llm.requests) == 1  # the model's round
    assert "je lance un minuteur" not in spoken and t("timer.not_started", "fr") not in spoken
    assert [timer.label for timer in home.timers.every(None)] == ["pâtes"]


async def test_an_alarm_claimed_beside_a_listing_is_still_a_claim(home: Home) -> None:
    # Review of M3-06 PR 3: listing the alarms only reads; it makes "je vous réveillerai"
    # true afterwards as a description, never an alarm set in this turn.
    listing = ToolCallRequest(id="c0", name="alarm_list", arguments={"day": "all"})
    llm = ScriptedLLM(
        [LLMDelta(text="Je vous réveillerai à 7 h."), LLMDelta(tool_call=listing),
         LLMDelta(finish_reason="tool_calls")],
        text("Très bien, je vous réveillerai à 7 h."),
    )  # fmt: skip
    current = home.turn(llm)
    question = "J'aimerais bien que tu me tires du lit vers sept heures, possible ?"
    assert await said(current, question) == [t("alarm.not_set", "fr") + "\n"]
    assert len(llm.requests) == 1


async def test_a_list_said_cleared_without_being_asked_is_no_claim(home: Home) -> None:
    # Review of M3-06 PR 3: true after a clear confirmed in an earlier turn.
    llm = ScriptedLLM(text("Oui, la liste a été vidée tout à l'heure."))
    current = home.turn(llm)
    assert await said(current, "Est-ce que la liste de courses est vide ?") == [
        "Oui, la liste a été vidée tout à l'heure.\n"
    ]


async def test_a_claim_followed_by_a_long_answer_is_replaced_without_waiting(
    home: Home,
) -> None:
    # A model that keeps talking after its claim is not about to call: the truth is said
    # once `CLAIM_DRAIN_CHARS` more have come, and a late call is not run.
    await home.add("lait")
    request = ToolCallRequest(id="c0", name="list_clear", arguments={"list": "courses"})
    streamed = [LLMDelta(text="J'ai vidé la liste de courses. ")]
    streamed += [LLMDelta(text="Bla bla. ") for _ in range(40)]  # as a stream comes
    llm = ScriptedLLM(
        [*streamed, LLMDelta(tool_call=request), LLMDelta(finish_reason="tool_calls")]
    )
    current = home.turn(llm)
    assert await said(current, "Vide la liste de courses.") == [NOT_CLEARED]
    assert current.awaiting is None and await home.items() == ["lait"]


async def test_a_claim_left_unsaid_is_not_sent_back_to_the_model(home: Home) -> None:
    # The timer runs, the list is read: the model is asked again, without the claim.
    reading = ToolCallRequest(id="c1", name="list_read", arguments={"list": "courses"})
    llm = ScriptedLLM(
        [LLMDelta(text="Je lance un minuteur pour les pâtes."), LLMDelta(tool_call=PASTA),
         LLMDelta(tool_call=reading), LLMDelta(finish_reason="tool_calls")],
        text("Et la liste est vide."),
    )  # fmt: skip
    current = home.turn(llm)
    await said(current, "Surveille les pâtes, et qu'y a-t-il sur la liste ?")
    assert len(llm.requests) == 2
    sent = [m.content for m in llm.requests[1][0] if m.role == "assistant"]
    assert sent and "minuteur" not in sent[-1]


async def test_a_memory_claimed_just_before_its_call_is_stored() -> None:
    from .test_turn import memory_turn

    memory = FactStore(":memory:")
    remember = ToolCallRequest(
        id="c0",
        name="memory_remember",
        arguments={"fact": "le vélo est bleu", "scope": "household"},
    )
    llm = ScriptedLLM(
        text("AUCUN"),  # the fast path's extraction finds no fact of its own
        [LLMDelta(text="Je m'en souviendrai."), LLMDelta(tool_call=remember),
         LLMDelta(finish_reason="tool_calls")],
    )  # fmt: skip
    spoken = "".join(await said(memory_turn(llm, memory), "Note que le vélo est bleu."))
    assert [fact.text for fact in memory.all()] == ["le vélo est bleu"]
    assert "Je m'en souviendrai" not in spoken


async def test_an_english_clear_said_done_without_the_call_is_replaced(home: Home) -> None:
    await home.add("milk", "shopping")
    current = home.turn(ScriptedLLM(text("I've cleared your shopping list.")))
    spoken = [piece async for piece in current.reply("Clear my shopping list.", "en")]
    assert spoken == [t("list.not_cleared", "en") + "\n"]


async def test_a_claim_then_more_words_then_its_call_waits_for_the_yes(home: Home) -> None:
    # The claim is found while the stream goes on: its call, still to come, is awaited.
    await home.add("lait")
    request = ToolCallRequest(id="c0", name="list_clear", arguments={"list": "courses"})
    llm = ScriptedLLM(
        [LLMDelta(text="C'est fait. "), LLMDelta(text="La liste est vide. "),
         LLMDelta(tool_call=request), LLMDelta(finish_reason="tool_calls")]
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(await said(current, "Vide la liste de courses."))
    assert spoken.strip() == RESTATED and current.awaiting is not None
    assert await home.items() == ["lait"]


async def test_after_a_call_a_claim_with_a_long_answer_is_not_waited_for(home: Home) -> None:
    # Second review of M3-06 PR 3: a call before the claim does not lift the limit.
    await home.add("lait")
    reading = ToolCallRequest(id="c0", name="list_read", arguments={"list": "courses"})
    streamed = [LLMDelta(tool_call=reading), LLMDelta(text="J'ai vidé la liste de courses. ")]
    streamed += [LLMDelta(text="Bla bla. ") for _ in range(40)]
    clearing_late = ToolCallRequest(id="c1", name="list_clear", arguments={"list": "courses"})
    llm = ScriptedLLM(
        [*streamed, LLMDelta(tool_call=clearing_late), LLMDelta(finish_reason="tool_calls")]
    )
    current = home.turn(llm)
    assert await said(current, "Vide la liste de courses.") == [NOT_CLEARED]
    assert current.awaiting is None


async def test_a_sentence_true_for_one_of_its_claims_lets_that_call_run(home: Home) -> None:
    # "La liste est effacée." claims a cleared list and a forgotten fact: the forget runs,
    # and Jarvis does not say that no list was emptied.
    home.memory.add("je suis allergique aux noix", "fr", scope="household")
    forget = ToolCallRequest(id="c0", name="memory_forget", arguments={"fact": "allergique"})
    llm = ScriptedLLM(
        [LLMDelta(text="La liste est effacée. "), LLMDelta(text="Plus rien. "),
         LLMDelta(tool_call=forget), LLMDelta(finish_reason="tool_calls")],
        text("D'accord."),
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(await said(current, "Efface la liste de mes allergies, et le reste."))
    assert t("list.not_cleared", "fr") not in spoken and len(llm.requests) == 1
    assert home.memory.all() == []  # forgotten


async def test_the_yes_does_not_clear_another_list_than_the_one_restated(home: Home) -> None:
    # Second review of M3-06 PR 3: "la liste" was courses, the only list; within the
    # window courses went and bricolage became the only list. The yes clears nothing.
    await home.add("lait")
    current = home.turn(ScriptedLLM(clearing("la liste")))
    spoken = "".join(await said(current, "Vide la liste."))
    assert spoken.strip() == RESTATED and current.awaiting is not None
    await home.remove("lait")
    await home.add("vis", "bricolage")
    _, outcome = await home.tools.confirm(current.awaiting[1].id, lang="fr")
    assert outcome.speech == t("confirm.changed", "fr")
    assert await home.items("bricolage") == ["vis"]


def said_then(sentence: str, request: ToolCallRequest) -> list[LLMDelta]:
    return [
        LLMDelta(text=sentence),
        LLMDelta(tool_call=request),
        LLMDelta(finish_reason="tool_calls"),
    ]


async def test_cancelling_an_alarm_said_done_before_its_call_is_no_list_claim(
    home: Home,
) -> None:
    # Third review of M3-06 PR 3: "clear the…" and "cleared your…" are not about lists.
    cancel = ToolCallRequest(id="c0", name="alarm_cancel", arguments={"time": "07:00"})
    llm = ScriptedLLM(said_then("Sure, I've cleared your alarm for tomorrow.", cancel))
    current = home.turn(llm)
    question = "Can you clear the wake-up for tomorrow? I'm off."
    spoken = "".join([piece async for piece in current.reply(question, "en")])
    assert t("list.not_cleared", "en") not in spoken
    assert [call.name for call, _ in current._calls] == ["alarm_cancel"]


async def test_cancelling_timers_said_done_before_its_call_is_no_list_claim(home: Home) -> None:
    started = ToolContext("call_0", "c", None, "fr")
    starting = time_and_timers_tool(home, "timer.start")
    await starting({"label": "pâtes", "minutes": 9}, started)
    cancel = ToolCallRequest(id="c0", name="timer_cancel", arguments={"label": "pâtes"})
    llm = ScriptedLLM(said_then("D'accord, les minuteurs ont été supprimés.", cancel))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Supprime tout, les minuteurs et les alarmes"))
    assert t("list.not_cleared", "fr") not in spoken
    assert home.timers.every(None) == []


async def test_removing_every_unit_of_an_item_said_done_first_is_no_clear(home: Home) -> None:
    await home.add("lait")
    await home.add("pain")
    remove = ToolCallRequest(
        id="c0", name="list_remove", arguments={"list": "courses", "item": "lait"}
    )
    llm = ScriptedLLM(said_then("C'est bon, j'ai tout enlevé.", remove))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Enlève tout le lait de la liste de courses"))
    assert t("list.not_cleared", "fr") not in spoken and await home.items() == ["pain"]


async def test_asking_whether_the_list_is_empty_is_no_request_to_empty_it(home: Home) -> None:
    llm = ScriptedLLM(text("Oui, la liste de courses a été vidée tout à l'heure."))
    current = home.turn(llm)
    assert await said(current, "Elle est vide, la liste de courses ?") == [
        "Oui, la liste de courses a été vidée tout à l'heure.\n"
    ]


async def test_answering_which_list_to_empty_is_a_request_to_empty_it(home: Home) -> None:
    # Third review of M3-06 PR 3: "Les courses." answers "Quelle liste dois-je vider ?".
    await home.add("lait")
    conversation = Conversation(system="s")
    conversation.add("Vide la liste.", t("list.which_list_clear", "fr"))
    llm = ScriptedLLM(clearing("courses", "C'est fait, j'ai vidé la liste de courses."))
    current = home.turn(llm, conversation)
    spoken = "".join(await said(current, "Les courses."))
    assert "C'est fait" not in spoken and spoken.strip() == RESTATED


def time_and_timers_tool(home: Home, name: str) -> Any:
    return home.tools._tools[name.replace(".", "_")].handler


@pytest.mark.parametrize(
    ("lang", "question", "answer"),
    [
        # Fourth review of M3-06 PR 3: false claims that must not be said.
        ("fr", "Vide-la.", "Je l'ai vidée."),
        ("fr", "Vide-la.", "C'est fait, j'ai tout enlevé."),
        ("fr", "Vide la liste de courses.", "Voilà, la liste de courses est maintenant vide."),
        ("fr", "Efface tout ce qu'il y a sur la liste de courses.", "J'ai vidé la liste."),
        ("fr", "Vide complètement la liste de courses.", "J'ai retiré tous les articles."),
        ("en", "Empty it.", "I've emptied the list."),
        ("en", "Clear the shopping list.", "Your shopping list is now empty."),
        ("en", "Can you clear my shopping list?", "I've cleared it."),
        ("en", "Clear my shopping list.", "Done."),
    ],
)
async def test_a_clear_claimed_without_any_call_is_replaced(
    home: Home, lang: str, question: str, answer: str
) -> None:
    await home.add("lait")
    current = home.turn(ScriptedLLM(text(answer)))
    spoken = [piece async for piece in current.reply(question, lang)]
    assert spoken == [t("list.not_cleared", lang) + "\n"]
    assert await home.items() == ["lait"]


@pytest.mark.parametrize(
    ("question", "answer", "call"),
    [
        # Fourth review of M3-06 PR 3: a claim never drops an action asked for; the call
        # says its own result.
        (
            "Vide la liste de courses, enfin non, enlève juste le lait.",
            "C'est fait, j'ai enlevé le lait.",
            ToolCallRequest(
                id="c0", name="list_remove", arguments={"list": "courses", "item": "lait"}
            ),
        ),
        (
            "Vide la liste, non, laisse. Surveille les pâtes pendant cinq minutes.",
            "C'est fait.",
            PASTA,
        ),
    ],
)
async def test_a_claim_before_another_acting_call_lets_it_run(
    home: Home, question: str, answer: str, call: ToolCallRequest
) -> None:
    await home.add("lait")
    await home.add("pain")
    current = home.turn(ScriptedLLM(said_then(answer, call)))
    spoken = "".join(await said(current, question))
    assert t("list.not_cleared", "fr") not in spoken and answer not in spoken
    assert [made.name for made, _ in current._calls] == [call.name]


async def test_done_after_jarvis_asked_which_list_is_a_claim(home: Home) -> None:
    await home.add("lait")
    conversation = Conversation(system="s")
    conversation.add("Vide la liste.", t("list.which_list_clear", "fr"))
    current = home.turn(ScriptedLLM(text("C'est fait.")), conversation)
    assert await said(current, "Les courses.") == [NOT_CLEARED]


async def test_after_a_no_to_the_restatement_a_removal_still_runs(home: Home) -> None:
    # The restatement was the last answer: "Non, enlève juste le lait." is no clear.
    await home.add("lait")
    await home.add("pain")
    conversation = Conversation(system="s")
    conversation.add("Vide la liste.", RESTATED)
    remove = ToolCallRequest(
        id="c0", name="list_remove", arguments={"list": "courses", "item": "lait"}
    )
    llm = ScriptedLLM(said_then("C'est fait, la liste est maintenant vide.", remove))
    current = home.turn(llm, conversation)
    await said(current, "Non, enlève juste le lait.")
    assert await home.items() == ["pain"]


EGGS = ToolCallRequest(id="c1", name="list_add", arguments={"list": "courses", "item": "oeufs"})


async def test_a_memory_claimed_beside_a_timer_is_told_not_saved(home: Home) -> None:
    # Fifth review of M3-06 PR 3: the timer runs, and the person learns the fact was not
    # kept; an allergy believed stored is worse than a dropped timer.
    llm = ScriptedLLM(
        text("AUCUN"),  # the fast path finds no fact of its own
        said_then("C'est noté, Camille est allergique aux noix.", PASTA),
    )
    current = home.turn(llm)
    spoken = "".join(
        await said(current, "Retiens que Camille est allergique aux noix, et surveille les pâtes.")
    )
    assert t("memory.not_saved_beside", "fr") in spoken and home.memory.all() == []
    assert [timer.label for timer in home.timers.every(None)] == ["pâtes"]


ALLERGY_AND_PASTA = (
    "Retiens que le voisin est allergique aux noix, et lance un minuteur de cinq minutes "
    "pour les pâtes."
)


@pytest.mark.parametrize(
    "answer",
    [
        # Sixth review of M3-06 PR 3: both claims in one sentence, or the true one first.
        "C'est noté, je lance un minuteur pour les pâtes.",
        "Je lance un minuteur pour les pâtes. C'est noté.",
    ],
)
async def test_a_memory_claim_beside_a_true_timer_claim_is_told(home: Home, answer: str) -> None:
    llm = ScriptedLLM(text("AUCUN"), said_then(answer, PASTA))
    current = home.turn(llm)
    spoken = "".join(await said(current, ALLERGY_AND_PASTA))
    assert t("memory.not_saved_beside", "fr") in spoken and home.memory.all() == []
    assert [timer.label for timer in home.timers.every(None)] == ["pâtes"]


async def test_a_reminder_asked_with_n_oublie_pas_is_no_memory_claim(home: Home) -> None:
    # "N'oublie pas de me rappeler…" asks a reminder: "je note" beside its timer is true.
    reminder = ToolCallRequest(
        id="c0", name="timer_start", arguments={"label": "linge", "minutes": 10}
    )
    llm = ScriptedLLM(said_then("Je note, je vous rappellerai le linge.", reminder))
    current = home.turn(llm)
    spoken = "".join(await said(current, "N'oublie pas de me rappeler le linge dans dix minutes."))
    assert t("memory.not_saved_beside", "fr") not in spoken
    assert t("memory.not_saved", "fr") not in spoken


async def test_a_forget_claimed_beside_a_removal_names_only_what_was_not_done(
    home: Home,
) -> None:
    # Sixth review of M3-06 PR 3: "Je n'ai rien effacé" right after a removal is false.
    await home.add("lait")
    remove = ToolCallRequest(
        id="c0", name="list_remove", arguments={"list": "courses", "item": "lait"}
    )
    llm = ScriptedLLM(said_then("C'est oublié.", remove))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Enlève le lait et oublie mon code de porte."))
    assert await home.items() == []
    assert t("memory.not_forgotten_beside", "fr") in spoken
    assert t("memory.not_forgotten", "fr") not in spoken


async def test_a_list_said_erased_beside_its_clear_is_no_memory_claim(home: Home) -> None:
    # "J'ai effacé la liste" also holds "j'ai effacé": one claim, true with its clear.
    await home.add("lait")
    current = home.turn(ScriptedLLM(clearing("courses", "J'ai effacé la liste de courses.")))
    spoken = "".join(await said(current, "Efface la liste de courses."))
    assert spoken.strip() == RESTATED and current.awaiting is not None


async def test_a_reminder_claimed_beside_an_item_added_is_told_not_set(home: Home) -> None:
    llm = ScriptedLLM(said_then("Je vous préviendrai dans cinq minutes.", EGGS))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Il nous faut des oeufs, et fais-moi signe plus tard."))
    assert len(llm.requests) == 1 and await home.items() == ["oeufs"]
    assert t("reminder.not_set_beside", "fr") in spoken


async def test_a_clear_claimed_beside_an_item_added_is_told_not_done(home: Home) -> None:
    await home.add("lait")
    llm = ScriptedLLM(said_then("J'ai vidé la liste de courses et ajouté des oeufs.", EGGS))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Vide la liste de courses, il nous faut des oeufs."))
    assert len(llm.requests) == 1 and await home.items() == ["lait", "oeufs"]
    assert spoken.strip().endswith(t("list.not_cleared_beside", "fr"))


@pytest.mark.parametrize(
    ("lang", "question", "answer"),
    [
        (
            "en",
            "Delete everything you know about my cat.",
            "I've deleted everything about your cat.",
        ),
        # Sixth review of M3-06 PR 3: the phrase the fifth review reported.
        ("fr", "Efface tout ce que tu sais sur mon chat.", "J'ai tout effacé sur ton chat."),
        (
            "fr",
            "Efface tout ce que tu sais sur mon chien.",
            "J'ai tout supprimé concernant ton chien.",
        ),
    ],
)
async def test_erasing_memories_said_done_gets_the_memory_s_message(
    home: Home, lang: str, question: str, answer: str
) -> None:
    # Fifth review of M3-06 PR 3: broad list phrases ("efface tout") come after memory.
    llm = ScriptedLLM(text(answer))
    current = home.turn(llm)
    spoken = "".join([piece async for piece in current.reply(question, lang)])
    assert t("list.not_cleared", lang) not in spoken
    assert t("memory.not_forgotten", lang) in spoken


async def test_a_list_erase_claimed_beside_another_call_is_no_memory_claim(home: Home) -> None:
    # "Efface la liste" asks to empty a list: "j'ai effacé" is not a forgotten fact.
    await home.add("lait")
    llm = ScriptedLLM(said_then("J'ai effacé la liste de courses.", EGGS))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Efface la liste de courses, il nous faut des oeufs."))
    assert t("list.not_cleared_beside", "fr") in spoken
    assert t("memory.not_forgotten_beside", "fr") not in spoken


@pytest.mark.parametrize(
    "pieces",
    [
        # Sixth review of M3-06 PR 3: the claim streamed after the true one, in a delta of
        # its own (drained) or in the same delta, followed by more text.
        ["Je lance un minuteur pour les pâtes. ", "Cinq minutes. ", "C'est noté. ", "Voilà."],
        ["Je lance un minuteur pour les pâtes. C'est noté. Bon appétit !"],
    ],
)
async def test_a_memory_claim_streamed_after_a_true_one_is_told(
    home: Home, pieces: list[str]
) -> None:
    llm = ScriptedLLM(
        text("AUCUN"),
        [*(LLMDelta(text=piece) for piece in pieces), LLMDelta(tool_call=PASTA),
         LLMDelta(finish_reason="tool_calls")],
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(await said(current, ALLERGY_AND_PASTA))
    assert t("memory.not_saved_beside", "fr") in spoken and home.memory.all() == []
    assert "Bon appétit" not in spoken and "Voilà" not in spoken


@pytest.mark.parametrize("answer", ["C'est fait.", "Le rappel a été enregistré."])
async def test_a_reminder_asked_and_said_done_without_a_call_is_not_said(
    home: Home, answer: str
) -> None:
    # Seventh review of M3-06 PR 3: "n'oublie pas de me rappeler" outranks the memory
    # request only for what is told beside other calls, not for "C'est fait." alone.
    current = home.turn(ScriptedLLM(text(answer), text(answer)))
    spoken = "".join(
        await said(current, "N'oublie pas de me rappeler d'appeler le plombier demain matin.")
    )
    assert answer not in spoken


@pytest.mark.parametrize(
    "answer", ["C'est parti pour le rappel de dix minutes.", "Je lance un minuteur de dix minutes."]
)
async def test_a_timer_claim_beside_a_reminder_set_is_not_told_untrue(
    home: Home, answer: str
) -> None:
    # Seventh review of M3-06 PR 3: a reminder makes "je vous préviendrai" true, and the
    # message beside it would deny the reminder just confirmed.
    reminder = ToolCallRequest(
        id="c0", name="reminder_set", arguments={"text": "sortir le gâteau", "minutes": 10}
    )
    llm = ScriptedLLM(said_then(answer, reminder))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Rappelle-moi de sortir le gâteau dans dix minutes."))
    assert t("timer.not_started_beside", "fr") not in spoken
    assert "Je vous le rappellerai" in spoken  # the reminder was set and said


async def test_a_list_emptied_with_broad_words_beside_an_add_is_told_not_cleared(
    home: Home,
) -> None:
    # Seventh review of M3-06 PR 3: "supprime tout de la liste" asks to empty the list.
    await home.add("lait")
    bread = ToolCallRequest(id="c1", name="list_add", arguments={"list": "courses", "item": "pain"})
    llm = ScriptedLLM(said_then("J'ai tout supprimé et ajouté du pain.", bread))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Supprime tout de la liste de courses et ajoute du pain."))
    assert t("list.not_cleared_beside", "fr") in spoken
    assert t("memory.not_forgotten_beside", "fr") not in spoken


async def test_an_untrue_claim_is_told_once_a_turn(home: Home) -> None:
    # Seventh review of M3-06 PR 3: told beside the timer, the same claim in the round
    # after (asked again to say what the list holds) is not told a second time.
    await home.add("lait")
    read = ToolCallRequest(id="c1", name="list_read", arguments={"list": "courses"})
    llm = ScriptedLLM(
        text("AUCUN"),
        [LLMDelta(text="C'est noté."), LLMDelta(tool_call=PASTA), LLMDelta(tool_call=read),
         LLMDelta(finish_reason="tool_calls")],
        text("C'est noté, il y a du lait."),
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(await said(current, ALLERGY_AND_PASTA))
    assert spoken.count(t("memory.not_saved_beside", "fr")) == 1
    assert t("memory.not_saved", "fr") not in spoken


async def test_an_alarm_set_claimed_beside_a_listing_and_a_timer_is_told(home: Home) -> None:
    # Eighth review of M3-06 PR 3: "je règle votre réveil" after a listing alone is still
    # false (M2-08), even when another claim of the alarms is made true by the listing.
    listing = ToolCallRequest(id="c1", name="alarm_list", arguments={"day": "all"})
    llm = ScriptedLLM(
        [LLMDelta(text="Je règle votre réveil pour 6 h 30."), LLMDelta(tool_call=listing),
         LLMDelta(tool_call=PASTA), LLMDelta(finish_reason="tool_calls")],
        text("Le minuteur des pâtes est lancé."),
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(
        await said(
            current, "Mets mon réveil à 6 h 30 et lance un minuteur de cinq minutes pour les pâtes."
        )
    )
    assert t("alarm.not_set_beside", "fr") in spoken


async def test_a_timer_claimed_beside_a_reminder_set_is_told_when_a_timer_was_asked(
    home: Home,
) -> None:
    # Eighth review of M3-06 PR 3: the timer asked and claimed, only the reminder set.
    reminder = ToolCallRequest(
        id="c0", name="reminder_set", arguments={"text": "appeler le plombier", "minutes": 60}
    )
    llm = ScriptedLLM(said_then("Minuteur lancé.", reminder))
    current = home.turn(llm)
    spoken = "".join(
        await said(
            current,
            "Lance un minuteur de cinq minutes pour les pâtes et rappelle-moi dans une heure "
            "d'appeler le plombier.",
        )
    )
    assert spoken.startswith("Je vous le rappellerai")
    assert t("timer.not_started_beside", "fr") in spoken
    assert t("reminder.not_set_beside", "fr") not in spoken


@pytest.mark.parametrize(
    "question",
    [
        "Efface tout ce qu'il y a sur la liste de courses et ajoute du pain.",
        "Supprime tous les articles de la liste de courses et ajoute du pain.",
    ],
)
async def test_a_list_emptied_in_other_words_beside_an_add_is_told_not_cleared(
    home: Home, question: str
) -> None:
    await home.add("lait")
    bread = ToolCallRequest(id="c1", name="list_add", arguments={"list": "courses", "item": "pain"})
    llm = ScriptedLLM(said_then("J'ai tout supprimé et ajouté du pain.", bread))
    current = home.turn(llm)
    spoken = "".join(await said(current, question))
    assert t("list.not_cleared_beside", "fr") in spoken
    assert t("memory.not_forgotten_beside", "fr") not in spoken


async def test_an_untrue_claim_told_beside_calls_is_not_told_again_beside_others(
    home: Home,
) -> None:
    await home.add("lait")
    read = ToolCallRequest(id="c1", name="list_read", arguments={"list": "courses"})
    llm = ScriptedLLM(
        text("AUCUN"),
        [LLMDelta(text="C'est noté."), LLMDelta(tool_call=PASTA), LLMDelta(tool_call=read),
         LLMDelta(finish_reason="tool_calls")],
        said_then("C'est noté.", EGGS),
        text("Voilà."),
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(await said(current, ALLERGY_AND_PASTA))
    assert await home.items() == ["lait", "oeufs"]
    assert spoken.count(t("memory.not_saved_beside", "fr")) == 1


async def test_a_reminder_claim_told_beside_calls_is_not_told_again_alone(home: Home) -> None:
    # Ninth review of M3-06 PR 3: once a turn, by the claim's own message.
    await home.add("lait")
    read = ToolCallRequest(id="c2", name="list_read", arguments={"list": "courses"})
    llm = ScriptedLLM(
        [LLMDelta(text="Je vous préviendrai plus tard."), LLMDelta(tool_call=EGGS),
         LLMDelta(tool_call=read), LLMDelta(finish_reason="tool_calls")],
        text("Il y a du lait et des oeufs. Je vous le rappellerai plus tard."),
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(
        await said(
            current,
            "Ajoute des oeufs, dis-moi ce qu'il y a sur la liste et fais-moi signe plus tard.",
        )
    )
    assert spoken.count(t("reminder.not_set_beside", "fr")) == 1
    assert t("timer.not_started", "fr") not in spoken


async def test_a_reminder_claim_after_a_timer_claim_told_is_still_told(home: Home) -> None:
    # Ninth review of M3-06 PR 3: the timer told missing does not silence the reminder.
    await home.add("lait")
    read = ToolCallRequest(id="c2", name="list_read", arguments={"list": "courses"})
    llm = ScriptedLLM(
        [LLMDelta(text="C'est parti pour cinq minutes."), LLMDelta(tool_call=EGGS),
         LLMDelta(tool_call=read), LLMDelta(finish_reason="tool_calls")],
        text("Je vous le rappellerai ce soir."),
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(
        await said(
            current,
            "Lance un minuteur de cinq minutes, ajoute des oeufs, dis-moi ce qu'il y a sur la "
            "liste et rappelle-moi ce soir d'appeler le plombier.",
        )
    )
    assert t("timer.not_started_beside", "fr") in spoken
    assert t("timer.not_started", "fr") in spoken


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Ninth review of M3-06 PR 3: a timer asked without the word, or in the plural.
        ("Préviens-moi dans dix minutes pour le four et ajoute des oeufs.",
         "Je lance un minuteur de dix minutes."),
        # Eleventh review: Jarvis's own phrase, with a duration, is a timer claim.
        ("Préviens-moi dans dix minutes pour le four et ajoute des oeufs.",
         "C'est parti pour dix minutes."),
        # Twelfth review: a typographic apostrophe, and the phrase after a comma.
        ("Préviens-moi dans dix minutes pour le four et ajoute des oeufs.",
         "C\u2019est parti pour dix minutes."),
        ("Préviens-moi dans dix minutes pour le four et ajoute des oeufs.",
         "Bien sûr, c'est parti pour dix minutes."),
        ("Lance deux minuteurs de cinq minutes et ajoute des oeufs.",
         "Je lance un minuteur pour chacun."),
    ],
)  # fmt: skip
async def test_a_timer_claimed_beside_an_add_is_told_without_the_word(
    home: Home, question: str, answer: str
) -> None:
    llm = ScriptedLLM(said_then(answer, EGGS))
    current = home.turn(llm)
    spoken = "".join(await said(current, question))
    assert await home.items() == ["oeufs"]
    assert t("timer.not_started_beside", "fr") in spoken


async def test_a_list_emptied_in_english_beside_an_add_is_told_not_cleared(home: Home) -> None:
    await home.add("lait")
    bread = ToolCallRequest(
        id="c1", name="list_add", arguments={"list": "courses", "item": "bread"}
    )
    llm = ScriptedLLM(said_then("I've emptied the list and added bread.", bread))
    current = home.turn(llm)
    question = "Remove all the items from the list and add bread."
    spoken = "".join([piece async for piece in current.reply(question, "en")])
    assert t("list.not_cleared_beside", "en") in spoken
    assert t("memory.not_forgotten_beside", "en") not in spoken


@pytest.mark.parametrize(
    ("question", "answer", "call"),
    [
        # Tenth review of M3-06 PR 3: "c'est parti pour" is Jarvis's own phrase for
        # anything; it claims a timer only when a timer was asked.
        ("Vide la liste de courses.", "C'est parti pour vider la liste.",
         ToolCallRequest(id="c0", name="list_clear", arguments={"list": "courses"})),
        # Fifteenth review: a duration in the request; the phrase is the list's claim.
        ("Vide la liste de courses, on part dans dix minutes.",
         "C'est parti pour vider la liste.",
         ToolCallRequest(id="c0", name="list_clear", arguments={"list": "courses"})),
        ("Ajoute des oeufs.", "C'est parti pour les courses.", EGGS),
    ],
)  # fmt: skip
async def test_a_generic_start_beside_other_calls_is_no_timer_claim(
    home: Home, question: str, answer: str, call: ToolCallRequest
) -> None:
    await home.add("lait")
    current = home.turn(ScriptedLLM(said_then(answer, call)))
    spoken = "".join(await said(current, question))
    assert t("timer.not_started_beside", "fr") not in spoken
    assert t("timer.not_started", "fr") not in spoken


async def test_a_generic_start_beside_a_reminder_is_told_when_a_timer_was_asked(
    home: Home,
) -> None:
    reminder = ToolCallRequest(
        id="c0", name="reminder_set", arguments={"text": "appeler le plombier", "minutes": 60}
    )
    llm = ScriptedLLM(said_then("C'est parti pour cinq minutes.", reminder))
    current = home.turn(llm)
    spoken = "".join(
        await said(
            current,
            "Lance deux minuteurs de cinq minutes et rappelle-moi dans une heure d'appeler le "
            "plombier.",
        )
    )
    assert t("timer.not_started_beside", "fr") in spoken


async def test_a_timer_claim_after_a_reminder_set_in_an_earlier_round_is_no_claim(
    home: Home,
) -> None:
    # Tenth review of M3-06 PR 3: the reminder set in round 1 makes "c'est parti pour
    # dix minutes" true in round 2 as well, when no timer was asked.
    await home.add("lait")
    reminder = ToolCallRequest(
        id="c0", name="reminder_set", arguments={"text": "sortir le four", "minutes": 10}
    )
    read = ToolCallRequest(id="c1", name="list_read", arguments={"list": "courses"})
    llm = ScriptedLLM(
        [LLMDelta(tool_call=reminder), LLMDelta(tool_call=read),
         LLMDelta(finish_reason="tool_calls")],
        text("Il y a du lait. C'est parti pour dix minutes."),
    )  # fmt: skip
    current = home.turn(llm)
    spoken = "".join(
        await said(
            current,
            "Rappelle-moi dans dix minutes de sortir le four et dis-moi ce qu'il y a sur la liste.",
        )
    )
    assert t("timer.not_started", "fr") not in spoken


async def test_a_generic_start_before_a_false_clear_leaves_the_list_s_message(
    home: Home,
) -> None:
    await home.add("lait")
    current = home.turn(ScriptedLLM(text("C'est parti pour vider la liste, c'est fait.")))
    assert await said(current, "Vide la liste de courses.") == [NOT_CLEARED]


@pytest.mark.parametrize(
    ("lang", "question", "answer"),
    [
        # Twelfth review of M3-06 PR 3: only Jarvis's own shape ("Starting ten minutes.")
        # is a timer claim, not "starting" or "c'est parti pour" in an ordinary answer.
        ("en", "How do I cook risotto?",
         "Toast the rice. Add the broth, starting ten minutes after the onions. Serve hot."),
        ("en", "How do I cook peas?",
         "Roast for an hour. Starting 10 minutes before the end, add the peas. Serve."),
        ("en", "How do I use the timer on my oven?",
         "Starting from the main screen, press the clock button. Then set the minutes."),
        # Fourteenth review: a duration in the request changes nothing in English.
        ("en", "Give me a pea recipe that takes thirty minutes.",
         "Roast for twenty minutes. Starting 10 minutes before the end, add the peas. Serve."),
    ],
)  # fmt: skip
async def test_a_start_in_an_ordinary_answer_is_said(
    home: Home, lang: str, question: str, answer: str
) -> None:
    current = home.turn(ScriptedLLM(text(answer)))
    spoken = "".join([piece async for piece in current.reply(question, lang)])
    assert " ".join(spoken.split()) == answer


async def test_instructions_starting_with_a_word_beside_a_timer_are_said(home: Home) -> None:
    rice = ToolCallRequest(id="c0", name="timer_start", arguments={"label": "riz", "minutes": 10})
    llm = ScriptedLLM(said_then("Starting with the rice: rinse it twice in cold water.", rice))
    current = home.turn(llm)
    question = "Start a ten minute timer for the rice and tell me how to cook it."
    spoken = "".join([piece async for piece in current.reply(question, "en")])
    assert "rinse it twice" in spoken


PASTA_ASKED = (
    "Pour le dîner de ce soir, tu peux surveiller les pâtes avec un minuteur de dix minutes ?"
)


@pytest.mark.parametrize(
    "answer",
    [
        # Thirteenth review of M3-06 PR 3: a timer asked, more words after the duration.
        "C'est parti pour dix minutes pour les pâtes !",
        "C'est parti pour dix minutes de cuisson.",
        "C'est parti pour vos dix minutes.",
        "C'est parti pour le compte à rebours.",
        "C'est parti pour dix minutes \u2013 je vous préviens.",
        # Fourteenth review: one-unit durations, and the phrase inside a clause.
        "C'est parti pour une heure pour le rôti !",
        "C'est parti pour un quart d'heure pour les pâtes !",
        "Alors c'est parti pour dix minutes !",
    ],
)
async def test_a_start_with_more_words_after_a_timer_asked_is_a_claim(
    home: Home, answer: str
) -> None:
    current = home.turn(ScriptedLLM(text(answer)))
    spoken = "".join(await said(current, PASTA_ASKED))
    assert spoken.strip() == t("timer.not_started", "fr")
    assert home.timers.every(None) == []


async def test_a_start_with_more_words_beside_an_add_is_told(home: Home) -> None:
    llm = ScriptedLLM(said_then("C'est parti pour dix minutes pour le four.", EGGS))
    current = home.turn(llm)
    spoken = "".join(
        await said(current, "Préviens-moi dans dix minutes pour le four et ajoute des oeufs.")
    )
    assert "C'est parti" not in spoken
    assert t("timer.not_started_beside", "fr") in spoken


async def test_a_start_after_a_timer_asked_without_a_duration_is_a_claim(home: Home) -> None:
    current = home.turn(ScriptedLLM(text("C'est parti pour dix minutes pour les pâtes !")))
    spoken = "".join(
        await said(current, "Pour ce soir, tu peux lancer un minuteur pour les pâtes ?")
    )
    assert spoken.strip() == t("timer.not_started", "fr")


async def test_a_start_beside_an_add_after_a_timer_named_without_a_duration_is_told(
    home: Home,
) -> None:
    # Fifteenth review of M3-06 PR 3: the timer named, no duration in the request.
    llm = ScriptedLLM(said_then("C'est parti pour les pâtes !", EGGS))
    current = home.turn(llm)
    spoken = "".join(await said(current, "Lance un minuteur pour les pâtes et ajoute des oeufs."))
    assert await home.items() == ["oeufs"]
    assert t("timer.not_started_beside", "fr") in spoken


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Sixteenth review of M3-06 PR 3: "vider" is not about a list unless one was asked.
        ("Tu peux lancer un minuteur pour vider le lave-vaisselle ?",
         "C'est parti pour vider le lave-vaisselle dans vingt minutes !"),
        ("Préviens-moi dans vingt minutes pour vider la machine.",
         "C'est parti pour vider la machine dans vingt minutes !"),
        ("Pour ce soir, tu peux lancer un minuteur pour effacer le tableau ?",
         "C'est parti pour effacer le tableau dans dix minutes."),
    ],
)  # fmt: skip
async def test_a_start_to_empty_something_else_is_a_timer_claim(
    home: Home, question: str, answer: str
) -> None:
    current = home.turn(ScriptedLLM(text(answer)))
    spoken = "".join(await said(current, question))
    assert spoken.strip() == t("timer.not_started", "fr")


async def test_a_start_to_empty_the_machine_beside_an_add_is_told(home: Home) -> None:
    llm = ScriptedLLM(said_then("C'est parti pour vider la machine dans vingt minutes !", EGGS))
    current = home.turn(llm)
    spoken = "".join(
        await said(
            current, "Préviens-moi dans vingt minutes pour vider la machine et ajoute des oeufs."
        )
    )
    assert "C'est parti" not in spoken
    assert t("timer.not_started_beside", "fr") in spoken


async def test_the_list_phrase_outranks_the_start_only_after_a_clear_asked(home: Home) -> None:
    current = home.turn(ScriptedLLM(text("C'est parti pour vider la liste dans dix minutes.")))
    spoken = "".join(await said(current, "Pour ce soir, lance un minuteur de dix minutes."))
    assert spoken.strip() == t("timer.not_started", "fr")


async def test_a_start_to_empty_the_list_with_a_duration_is_a_timer_claim(home: Home) -> None:
    # Seventeenth review of M3-06 PR 3: a list claim never holds a duration.
    current = home.turn(ScriptedLLM(text("C'est parti pour vider la liste dans vingt minutes !")))
    spoken = "".join(
        await said(current, "Préviens-moi dans vingt minutes pour vider la liste des courses.")
    )
    assert spoken.strip() == t("timer.not_started", "fr")


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Vide les courses.", "C'est parti pour vider les courses !"),
        ("Efface la liste de courses.", "C'est parti pour effacer ta liste !"),
    ],
)
async def test_more_list_starts_get_the_list_s_message(
    home: Home, question: str, answer: str
) -> None:
    await home.add("lait")
    current = home.turn(ScriptedLLM(text(answer)))
    assert await said(current, question) == [NOT_CLEARED]
