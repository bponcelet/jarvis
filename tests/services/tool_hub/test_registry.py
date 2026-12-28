"""`tool-hub` registry: offers allowed tools, runs only what `policy` allowed (ticket P-05)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import numpy as np
import numpy.typing as npt
import pytest

from jarvis.backends.fake import FakeEmbedder
from jarvis.services.memory.store import FactStore
from jarvis.services.policy.policy import DEFAULT_PERMISSIONS, Overrides, Policy, Role
from jarvis.services.scheduler.timers import Timer, Timers
from jarvis.services.tool_hub.manifest import ManifestError
from jarvis.services.tool_hub.plugin import PluginEvent, PluginServices
from jarvis.services.tool_hub.registry import MAX_TOOLS, ToolRegistry
from jarvis.shared.config import JarvisConfig, LLMSettings, TimerSettings
from jarvis.shared.engines import EmbeddingRole, EngineUnavailableError, ToolCallRequest
from jarvis.shared.events import ActionDecision, Decision, ToolStatus

from . import plugins

BUDGET = 8  # the rooms' twelve tools are more

MANIFEST = """
id: kitchen
version: 0.1.0
scope: household
transport: in-process
entry: tests.services.tool_hub.plugins:create
capability: {fr: gérer la cuisine, en: run the kitchen}
tools:
  - name: kitchen.timer
    description: Start a timer.
    category: timers
    side_effect: reversible
    parameters: {type: object, properties: {label: {type: string}}, required: [label]}
  - name: kitchen.broken
    description: Always fails.
    category: info
    side_effect: none
    parameters: {type: object, properties: {secret: {type: string}}, required: [secret]}
  - name: kitchen.secret
    description: Not for guests.
    category: messages
    side_effect: reversible
    parameters: {type: object, properties: {to: {type: string}}, required: [to]}
"""
REMOTE = """
id: remote
version: 0.1.0
scope: household
transport: stdio
command: [python, -m, nowhere]
capability: {fr: faire une chose lointaine, en: do a remote thing}
tools:
  - name: remote.thing
    description: x
    category: info
    side_effect: none
    parameters: {type: object, properties: {q: {type: string}}, required: [q]}
"""


@pytest.fixture
def plugin_dir(tmp_path: Path) -> Path:
    for name, text in {"kitchen": MANIFEST}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def services() -> PluginServices:
    return PluginServices(config=JarvisConfig(llm=LLMSettings(model="m")), timers=None)


def registry(plugin_dir: Path, **policy: object) -> ToolRegistry:
    plugins.CALLS.clear()
    return ToolRegistry.load(services(), directory=plugin_dir, policy=Policy(**policy))  # type: ignore[arg-type]


def request(name: str = "kitchen_timer", **arguments: object) -> ToolCallRequest:
    return ToolCallRequest(id="c1", name=name, arguments=dict(arguments))


def test_in_process_plugins_are_loaded(plugin_dir: Path) -> None:
    tools = registry(plugin_dir)
    assert [spec.name for spec in tools.specs(None)] == [
        "kitchen_timer",
        "kitchen_broken",
        "kitchen_secret",
    ]
    assert tools.specs(None)[0].parameters["required"] == ["label"]


async def test_a_stdio_plugin_is_loaded_without_starting_its_process(plugin_dir: Path) -> None:
    # M2-02: the process starts at the first call, or with `start()`.
    (plugin_dir / "remote").mkdir()
    (plugin_dir / "remote" / "manifest.yaml").write_text(REMOTE, encoding="utf-8")
    tools = registry(plugin_dir)
    assert "remote_thing" in [spec.name for spec in tools.specs(None)]
    assert tools.host is not None and not tools.host.plugins["remote"].running
    await tools.aclose()


def test_a_hidden_tool_is_never_offered_but_can_be_run(plugin_dir: Path) -> None:
    # ADR 0018: stop, export and erase are called by Jarvis, not by the model.
    path = plugin_dir / "kitchen" / "manifest.yaml"
    text = path.read_text(encoding="utf-8").replace(
        "description: Start a timer.\n", "description: Start a timer.\n    hidden: true\n", 1
    )
    path.write_text(text, encoding="utf-8")
    tools = registry(plugin_dir)
    assert "kitchen_timer" not in [spec.name for spec in tools.specs(None)]
    assert tools.tool("kitchen_timer") is not None


GARDEN = """
id: garden
version: 0.1.0
scope: household
transport: in-process
entry: tests.services.tool_hub.plugins:create_garden
capability: {fr: arroser le jardin, en: water the garden}
tools:
  - name: garden.water
    description: Water the garden.
    category: messages
    side_effect: reversible
    parameters: {type: object, properties: {zone: {type: string}}, required: [zone]}
"""


def with_garden(plugin_dir: Path) -> Path:
    (plugin_dir / "garden").mkdir()
    (plugin_dir / "garden" / "manifest.yaml").write_text(GARDEN, encoding="utf-8")
    return plugin_dir


def test_capabilities_are_those_of_the_loaded_plugins_in_the_language(
    plugin_dir: Path,
) -> None:
    # M1-15: what the system prompt says Jarvis can do.
    tools = registry(with_garden(plugin_dir))
    assert tools.capabilities(None, "fr") == ["arroser le jardin", "gérer la cuisine"]
    assert tools.capabilities(None, "en") == ["water the garden", "run the kitchen"]
    assert tools.capabilities(None, "nl") == ["water the garden", "run the kitchen"]  # English


def test_the_capabilities_are_the_same_whoever_speaks(plugin_dir: Path) -> None:
    # M3-04: the system prompt stays the same for every role, so the cache holds; a
    # guest may not send messages, yet the garden stays: `policy` decides the call.
    tools = registry(with_garden(plugin_dir), roles={"visitor": "guest"})
    assert tools.capabilities("visitor", "fr") == tools.capabilities(None, "fr")
    assert len(tools.capabilities(None, "fr")) == 2


def test_a_plugin_left_out_is_neither_offered_nor_a_capability(plugin_dir: Path) -> None:
    tools = ToolRegistry.load(services(), directory=plugin_dir, without={"kitchen"})
    assert tools.specs(None) == [] and tools.capabilities(None, "fr") == []
    with pytest.raises(ManifestError, match="greenhouse"):
        ToolRegistry.load(services(), directory=plugin_dir, without={"greenhouse"})


ROOMS = "abcdefghijkl"  # twelve tools, more than the budget


def with_rooms(plugin_dir: Path) -> Path:
    """A plugin with one tool per room: "Light the kitchen" is near `rooms.light_a`."""
    words = [
        "kitchen",
        "garden",
        "garage",
        "attic",
        "cellar",
        "bathroom",
        "bedroom",
        "office",
        "porch",
        "pantry",
        "laundry",
        "hallway",
    ]
    tools = "".join(
        f"  - name: rooms.light_{letter}\n    description: Light the {word}.\n"
        "    category: info\n    side_effect: none\n"
        "    parameters: {type: object, properties: {q: {type: string}}, required: [q]}\n"
        for letter, word in zip(ROOMS, words, strict=True)
    )
    manifest = (
        "id: rooms\nversion: 0.1.0\nscope: household\ntransport: in-process\n"
        "entry: tests.services.tool_hub.plugins:create_rooms\n"
        "capability: {fr: allumer les pièces, en: light the rooms}\ntools:\n" + tools
    )
    (plugin_dir / "rooms").mkdir()
    (plugin_dir / "rooms" / "manifest.yaml").write_text(manifest, encoding="utf-8")
    return plugin_dir


def rooms_registry(
    plugin_dir: Path, embedder: FakeEmbedder | None, **policy: object
) -> ToolRegistry:
    return ToolRegistry.load(
        services(),
        directory=with_rooms(plugin_dir),
        policy=Policy(**policy),
        embedder=embedder,  # type: ignore[arg-type]
        max_per_turn=BUDGET,
    )


async def offered(tools: ToolRegistry, request: str, *, keep: tuple[str, ...] = ()) -> list[str]:
    return [spec.name for spec in await tools.offered(None, request, "en", keep=keep)]


async def test_within_the_budget_every_allowed_tool_is_offered(plugin_dir: Path) -> None:
    embedder = FakeEmbedder()
    tools = ToolRegistry.load(services(), directory=plugin_dir, embedder=embedder)
    assert await offered(tools, "Light the kitchen") == [
        "kitchen_timer",
        "kitchen_broken",
        "kitchen_secret",
    ]
    assert embedder.calls == 0  # nothing to choose: no embedding


async def test_beyond_the_budget_the_nearest_tools_are_offered(plugin_dir: Path) -> None:
    # M2-01: twelve room tools and three kitchen ones; the budget is 8 (ADR 0004). The
    # hallway comes last in load order: only the embedding brings it in.
    tools = rooms_registry(plugin_dir, FakeEmbedder())
    chosen = await offered(tools, "Please light the hallway.")
    assert len(chosen) == BUDGET and "rooms_light_l" in chosen
    assert chosen == [spec.name for spec in tools.specs(None) if spec.name in chosen]  # load order
    assert "kitchen_timer" not in chosen  # "Start a timer." shares no word


def with_remembering_room(plugin_dir: Path) -> Path:
    """The laundry tool is offered only when the request holds a "remember" phrase."""
    path = with_rooms(plugin_dir) / "rooms" / "manifest.yaml"
    text = path.read_text(encoding="utf-8").replace(
        "description: Light the laundry.\n",
        "description: Light the laundry.\n    offered_when: memory.remember_words\n",
    )
    path.write_text(text, encoding="utf-8")
    return plugin_dir


async def test_a_tool_asked_by_its_words_is_kept_beyond_the_budget(plugin_dir: Path) -> None:
    tools = ToolRegistry.load(
        services(),
        directory=with_remembering_room(plugin_dir),
        embedder=FakeEmbedder(),
        max_per_turn=BUDGET,
    )
    chosen = [s.name for s in await tools.offered(None, "Souviens-toi du garage.", "fr")]
    assert "rooms_light_k" in chosen and len(chosen) == BUDGET
    without = [s.name for s in await tools.offered(None, "Allume le garage.", "fr")]
    assert "rooms_light_k" not in without


def test_remembering_is_not_offered_for_a_reminder_request() -> None:
    # M2-07: "n'oublie pas" inside "n'oublie pas de me rappeler" asks for a reminder.
    config = JarvisConfig(llm=LLMSettings(model="m"))
    memory = PluginServices(config=config, memory=FactStore(":memory:"))
    tools = ToolRegistry.load(memory, in_process=True)

    def offers(request: str) -> bool:
        return "memory_remember" in [s.name for s in tools.specs(None, request, "fr")]

    assert not offers("N'oublie pas de me rappeler ce soir de prendre mes médicaments")
    assert offers("N'oublie pas que mon frère arrive demain")
    assert offers(
        "Rappelle-toi que je dois prendre mes médicaments, et n'oublie pas de me rappeler"
    )


async def test_forced_tools_are_cut_at_the_budget_without_embedding(plugin_dir: Path) -> None:
    embedder = FakeEmbedder()
    tools = ToolRegistry.load(
        services(),
        directory=with_remembering_room(plugin_dir),
        embedder=embedder,
        max_per_turn=1,
    )
    chosen = await tools.offered(
        None, "Souviens-toi du garage.", "fr", keep=("kitchen_timer", "nowhere", "kitchen_timer")
    )
    assert [spec.name for spec in chosen] == ["rooms_light_k"]  # asked first, then kept
    assert embedder.calls == 0  # nothing left to choose


async def test_tools_are_embedded_once(plugin_dir: Path) -> None:
    embedder = FakeEmbedder()
    tools = rooms_registry(plugin_dir, embedder)
    await tools.warm_up()
    assert embedder.calls == 1
    await asyncio.gather(*(offered(tools, f"Light the {room}.") for room in ("attic", "porch")))
    assert embedder.calls == 3  # one query per turn, the tools never again


class BrokenEmbedder(FakeEmbedder):
    async def embed(self, texts: Sequence[str], role: EmbeddingRole) -> npt.NDArray[np.float32]:
        raise EngineUnavailableError("no model")


async def test_a_broken_embedder_falls_back_to_shared_words(
    plugin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Review of M2-01: a missing model must not make every turn fail.
    caplog.set_level(logging.WARNING)
    tools = rooms_registry(plugin_dir, BrokenEmbedder())
    await tools.warm_up()  # says nothing, fails nothing
    hallway = await offered(tools, "Please light the hallway.")
    assert len(hallway) == BUDGET and "rooms_light_l" in hallway
    assert "rooms_light_i" in await offered(tools, "Light the porch.")
    assert sum("embedder" in r.getMessage() for r in caplog.records) == 1


async def test_a_tool_denied_to_the_speaker_is_still_offered(plugin_dir: Path) -> None:
    # M3-04: a guest asking for it must reach `policy`, which leads to "qui me parle ?".
    tools = rooms_registry(plugin_dir, FakeEmbedder(), roles={"visitor": "guest"})
    chosen = [spec.name for spec in await tools.offered("visitor", "Send a secret message.", "en")]
    assert "kitchen_secret" in chosen


async def test_a_tool_used_earlier_in_the_conversation_stays_offered(plugin_dir: Path) -> None:
    # "Start a timer for the pasta." then "Cancel it.": the second request names nothing.
    tools = rooms_registry(plugin_dir, FakeEmbedder())
    assert "kitchen_timer" in await offered(
        tools, "Light the attic and the cellar.", keep=("kitchen_timer",)
    )
    assert len(await offered(tools, "Cancel it.", keep=("kitchen_timer",))) == BUDGET


async def test_without_an_embedder_the_tools_sharing_words_are_offered(
    plugin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    tools = rooms_registry(plugin_dir, None)
    chosen = await offered(tools, "Please light the hallway.")
    assert len(chosen) == BUDGET and "rooms_light_l" in chosen
    assert any("no embedder" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("request_text", "tool"),
    [
        ("Quel temps fera-t-il demain ?", "weather_forecast"),
        ("Cherche les horaires de la piscine", "web_search"),
        ("Quelle heure est-il à Tokyo ?", "time_now"),
        ("Enlève le lait de la liste de courses", "list_remove"),
    ],
)
async def test_without_an_embedder_the_real_tools_keep_the_weather_and_the_web(
    request_text: str, tool: str
) -> None:
    """Review of M2-05: with 11 tools and no embedder, the first loaded (the lists) pushed
    the weather and the web search out of every turn."""
    config = JarvisConfig(llm=LLMSettings(model="m"))
    tools = ToolRegistry.load(PluginServices(config=config), max_per_turn=BUDGET)
    names = [spec.name for spec in await tools.offered(None, request_text, "fr")]
    assert len(names) == BUDGET and tool in names


async def test_tool_examples_bring_their_requests_nearer(plugin_dir: Path) -> None:
    # A manifest's `examples` are embedded with the description, never shown to the model.
    path = with_rooms(plugin_dir) / "rooms" / "manifest.yaml"
    text = path.read_text(encoding="utf-8").replace(
        "description: Light the hallway.\n",
        "description: Light the hallway.\n    examples: {fr: [Allume le couloir]}\n",
    )
    path.write_text(text, encoding="utf-8")
    tools = ToolRegistry.load(services(), directory=plugin_dir, embedder=FakeEmbedder())
    assert "rooms_light_l" in await offered(tools, "Allume le couloir !")
    assert all("Allume" not in spec.description for spec in tools.specs(None))


def test_capabilities_name_every_allowed_plugin(plugin_dir: Path) -> None:
    # ADR 0017: with selection per turn, the prompt names every allowed plugin, not only
    # those of the first eight tools.
    tools = rooms_registry(plugin_dir, FakeEmbedder())
    assert len(tools.specs(None)) == 15
    assert tools.capabilities(None, "fr") == ["gérer la cuisine", "allumer les pièces"]


def test_the_model_sees_the_same_tools_whoever_speaks(plugin_dir: Path) -> None:
    tools = registry(plugin_dir, roles={"visitor": "guest", "prf_kid": "child"})
    names = [spec.name for spec in tools.specs(None)]
    assert "kitchen_secret" in names
    assert [spec.name for spec in tools.specs("visitor")] == names
    assert [spec.name for spec in tools.specs("prf_kid")] == names


def test_at_most_twenty_tools_are_offered() -> None:  # ADR 0004, amended in M2-07
    assert MAX_TOOLS == 20 == JarvisConfig(llm=LLMSettings(model="m")).tools.max_per_turn


async def test_an_allowed_call_runs_and_returns_the_envelope(plugin_dir: Path) -> None:
    tools = registry(plugin_dir)
    tool, outcome = await tools.run(
        request(label="pâtes"), conversation_id="conv_1", profile_id=None, lang="fr", role=None
    )
    assert tool is not None and tool.name == "kitchen.timer"
    assert outcome.status is ToolStatus.DONE and outcome.summary == "timer pâtes started"
    ((name, arguments, context),) = plugins.CALLS
    assert (name, arguments, context.lang, context.conversation_id) == (
        "kitchen.timer",
        {"label": "pâtes"},
        "fr",
        "conv_1",
    )
    result = outcome.result(call_id=context.call_id, source="kitchen", lang="fr")
    assert result.untrusted and result.status is ToolStatus.DONE  # the normalised envelope


async def test_execution_needs_the_allowed_decision_of_that_very_call(plugin_dir: Path) -> None:
    tools = registry(plugin_dir)
    call, decision = tools.submit(
        request(label="x"), conversation_id="conv_1", profile_id=None, lang="fr", role=None
    )
    assert decision.decision is Decision.ALLOWED

    other = ActionDecision(call_id="call_other", decision=Decision.ALLOWED, reason="", lang="fr")
    denied = ActionDecision(call_id=call.id, decision=Decision.DENIED, reason="", lang="fr")
    for wrong in (other, denied):
        outcome = await tools.execute(call, wrong, lang="fr")
        assert outcome.status is ToolStatus.FAILED
    assert plugins.CALLS == []  # never executed

    assert (await tools.execute(call, decision, lang="fr")).status is ToolStatus.DONE


async def test_the_decision_is_checked_again_at_execution(plugin_dir: Path) -> None:
    roles: dict[str, str] = {"prf_camille": "parent"}
    tools = registry(plugin_dir, roles=roles)
    call, decision = tools.submit(
        request("kitchen_secret"),
        conversation_id="conv_1",
        profile_id="prf_camille",
        lang="fr",
        role=None,
    )
    assert decision.decision is Decision.ALLOWED
    roles["prf_camille"] = "guest"  # permissions changed between the decision and the execution
    assert (await tools.execute(call, decision, lang="fr")).status is ToolStatus.FAILED


async def test_a_denied_call_is_not_run_and_says_so(plugin_dir: Path) -> None:
    tools = registry(plugin_dir, roles={"visitor": "guest"})
    _, outcome = await tools.run(
        request("kitchen_secret"),
        conversation_id="conv_1",
        profile_id="visitor",
        lang="fr",
        role=None,
    )
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je n'ai pas le droit de faire ça."


@pytest.mark.parametrize(
    "bad",
    [
        ToolCallRequest(id="c1", name="kitchen_timer", invalid_arguments="{label: oops"),
        ToolCallRequest(id="c1", name="kitchen_timer", arguments={"colour": "blue"}),
        ToolCallRequest(id="c1", name="kitchen_teleport"),
    ],
)
async def test_bad_calls_fail_without_running(plugin_dir: Path, bad: ToolCallRequest) -> None:
    tools = registry(plugin_dir)
    _, outcome = await tools.run(
        bad, conversation_id="conv_1", profile_id=None, lang="fr", role=None
    )
    assert outcome.status is ToolStatus.FAILED
    assert plugins.CALLS == []


async def test_a_crashing_tool_fails_and_its_arguments_are_not_logged(
    plugin_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    tools = registry(plugin_dir)
    _, outcome = await tools.run(
        request("kitchen_broken", secret="my diary"),
        conversation_id="conv_1",
        profile_id=None,
        lang="fr",
        role=None,
    )
    assert outcome.status is ToolStatus.FAILED
    logged = " ".join(record.getMessage() + str(record.__dict__) for record in caplog.records)
    assert "kitchen.broken" in logged and "my diary" not in logged


def test_a_manifest_tool_without_a_handler_is_an_error(plugin_dir: Path) -> None:
    text = MANIFEST + (
        "  - name: kitchen.ghost\n    description: x\n    category: info\n"
        "    side_effect: none\n"
        "    parameters: {type: object, properties: {q: {type: string}}, required: [q]}\n"
    )
    (plugin_dir / "kitchen" / "manifest.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ManifestError, match=r"kitchen\.ghost"):
        registry(plugin_dir)


async def no_ring(timer: Timer) -> None:
    pass


async def test_some_tools_are_offered_only_when_the_request_asks_for_them() -> None:
    # P-06: the model stored "Mon frère arrive demain soir." 5 times out of 5 although
    # the prompt said never to remember on its own initiative.
    timers = Timers(no_ring, ring_interval_s=10, ring_timeout_s=300)
    config = JarvisConfig(llm=LLMSettings(model="m"))
    memory = FactStore(":memory:")
    tools = ToolRegistry.load(PluginServices(config=config, timers=timers, memory=memory))

    def offered(request: str) -> list[str]:
        return [spec.name for spec in tools.specs(None, request, "fr")]

    assert "memory_remember" in offered("Souviens-toi que mon frère s'appelle Antoine.")
    assert "memory_remember" not in offered("Mon frère arrive demain soir.")
    assert "memory_forget" not in offered("Mon frère arrive demain soir.")
    assert "memory_forget" in offered("Oublie que la voisine s'appelle Claire.")
    assert "time_now" in offered("Mon frère arrive demain soir.")  # the others always are
    assert "memory_remember" in [spec.name for spec in tools.specs(None)]  # no request: all
    await timers.close()


# M2-03: the repository's timers plugin in this process, its rings as events.

FAST = TimerSettings.model_construct(ring_interval_s=0.05, ring_timeout_s=10.0)


def timers_registry(**policy: Any) -> ToolRegistry:
    config = JarvisConfig(llm=LLMSettings(model="m"), timers=FAST)
    return ToolRegistry.load(
        PluginServices(config=config),
        without=("memory", "weather", "web_search"),
        in_process=True,
        policy=Policy(**policy),
    )


async def ring_of(tools: ToolRegistry) -> list[tuple[str, PluginEvent]]:
    heard: list[tuple[str, PluginEvent]] = []

    async def sink(plugin_id: str, event: PluginEvent) -> None:
        heard.append((plugin_id, event))

    tools.on_event = sink
    start = ToolCallRequest(
        id="c1", name="timer_start", arguments={"label": "pâtes", "minutes": 0.01}
    )
    _, outcome = await tools.run(start, conversation_id="c", profile_id=None, lang="fr", role=None)
    assert outcome.status is ToolStatus.DONE
    for _ in range(300):
        if heard:
            break
        await asyncio.sleep(0.01)
    return heard


async def test_an_in_process_plugin_s_rings_reach_on_event_and_stop_goes_through_policy() -> None:
    tools = timers_registry()
    try:
        heard = await ring_of(tools)
        ((plugin_id, ring), *_) = heard
        assert plugin_id == "time_and_timers" and ring.kind == "ring" and ring.ring_id
        assert tools.stop_tools() == {"time_and_timers": "timer.stop", "reminders": "reminder.stop"}
        assert (
            await tools.stop(
                "weather",
                [ring.ring_id],
                conversation_id="c",
                profile_id=None,
                lang="fr",
                role=None,
            )
            is None
        )
        outcome = await tools.stop(
            plugin_id, [ring.ring_id], conversation_id="c", profile_id=None, lang="fr", role=None
        )
        assert outcome is not None and outcome.speech == "Minuteur pâtes arrêté."
    finally:
        await tools.aclose()


async def test_stop_is_refused_when_policy_refuses_it() -> None:
    denied = {"timers": {"parent": Decision.DENIED}}
    tools = timers_registry(permissions={**DEFAULT_PERMISSIONS, **denied})
    try:
        outcome = await tools.stop(
            "time_and_timers",
            ["timer_x"],
            conversation_id="c",
            profile_id=None,
            lang="fr",
            role=None,
        )
        assert outcome is not None and outcome.status is ToolStatus.FAILED
    finally:
        await tools.aclose()


async def test_the_model_cannot_call_a_hidden_tool() -> None:
    tools = timers_registry()
    try:
        assert "timer_stop" not in {spec.name for spec in tools.specs(None)}
        request = ToolCallRequest(id="c1", name="timer_stop", arguments={"ring_ids": ["timer_x"]})
        manifest, outcome = await tools.run(
            request, conversation_id="c", profile_id=None, lang="fr", role=None
        )
        assert manifest is None and outcome.status is ToolStatus.FAILED
        assert "unknown tool" in outcome.summary
    finally:
        await tools.aclose()


def test_in_process_takes_plugin_ids_not_a_string() -> None:
    config = JarvisConfig(llm=LLMSettings(model="m"))
    with pytest.raises(TypeError):
        ToolRegistry.load(PluginServices(config=config), in_process="memory")  # type: ignore[arg-type]


def test_hidden_tools_neither_count_for_nor_go_through_the_selection() -> None:
    # Eleven tools the model may be offered, all of them: no embeddings to load (review of
    # M2-03; ADR 0004 as amended in M2-05).
    config = JarvisConfig(llm=LLMSettings(model="m"))
    tools = ToolRegistry.load(PluginServices(config=config), embedder=FakeEmbedder())
    assert len(tools.specs(None)) < len(tools.names())  # no process started
    assert len(tools.specs(None)) <= MAX_TOOLS
    assert not tools.chooses


def test_beyond_the_budget_the_selection_chooses_the_tools() -> None:
    config = JarvisConfig(llm=LLMSettings(model="m"))
    tools = ToolRegistry.load(
        PluginServices(config=config), embedder=FakeEmbedder(), max_per_turn=BUDGET
    )
    assert len(tools.specs(None)) > BUDGET  # hidden tools still left out
    assert tools.chooses


def test_erasing_timers_waits_for_a_confirmation() -> None:
    tools = timers_registry()
    erase = tools.tool("timer_erase")
    assert erase is not None and erase.hidden
    request = ToolCallRequest(id="c1", name="timer_erase", arguments={"profile_id": "p_1"})
    _, decision = tools.submit(request, conversation_id="c", profile_id=None, lang="fr", role=None)
    assert decision.decision is Decision.NEEDS_CONFIRMATION


async def test_the_model_cannot_call_erase() -> None:
    tools = timers_registry()
    try:
        request = ToolCallRequest(id="c1", name="timer_erase", arguments={"profile_id": "p_1"})
        manifest, outcome = await tools.run(
            request, conversation_id="c", profile_id=None, lang="fr", role=None
        )
        assert manifest is None and "unknown tool" in outcome.summary
    finally:
        await tools.aclose()


async def test_a_role_only_call_is_decided_by_its_role(plugin_dir: Path) -> None:
    # A guest, or the less privileged of two close voices (M3-04): no profile, a role.
    tools = registry(plugin_dir, roles={})
    _, denied = await tools.run(
        request("kitchen_secret"), conversation_id="c", profile_id=None, lang="fr", role="guest"
    )
    assert (
        denied.status is ToolStatus.FAILED and denied.speech == "Je n'ai pas le droit de faire ça."
    )
    call, decision = tools.submit(
        request("kitchen_secret"), conversation_id="c", profile_id=None, lang="fr", role="child"
    )
    assert call.role == "child" and decision.decision is Decision.ALLOWED


async def test_a_member_s_role_wins_over_the_call_s_role(plugin_dir: Path) -> None:
    roles = {"prf_child": "guest"}  # read fresh from the profile, at decision and execution
    tools = registry(plugin_dir, roles=roles)
    _, outcome = await tools.run(
        request("kitchen_secret"),
        conversation_id="c",
        profile_id="prf_child",
        lang="fr",
        role="parent",
    )
    assert outcome.status is ToolStatus.FAILED


async def test_an_unknown_profile_id_is_a_guest(plugin_dir: Path) -> None:
    tools = registry(plugin_dir, roles={})
    _, outcome = await tools.run(
        request("kitchen_secret"), conversation_id="c", profile_id="prf_gone", lang="fr", role=None
    )
    assert outcome.status is ToolStatus.FAILED


async def test_a_call_policy_denies_is_marked_denied_not_only_failed() -> None:
    # M3-04: the turn tells a denial from a failure, to ask "qui me parle ?".
    denied = {"timers": {**DEFAULT_PERMISSIONS["timers"], "guest": Decision.DENIED}}
    tools = timers_registry(permissions={**DEFAULT_PERMISSIONS, **denied})
    try:
        request = ToolCallRequest(id="c1", name="timer_start", arguments={"minutes": 5})
        _, outcome = await tools.run(
            request, conversation_id="c", profile_id=None, lang="fr", role="guest"
        )
        assert outcome.status is ToolStatus.FAILED and outcome.denied
        _, allowed = await tools.run(
            request, conversation_id="c", profile_id=None, lang="fr", role="adult"
        )
        assert not allowed.denied
    finally:
        await tools.aclose()


async def test_a_cell_changed_between_decision_and_execution_stops_the_call(
    plugin_dir: Path,
) -> None:
    # M3-05: `jarvis permission set` while a call waits; AGENTS rule 3.
    cells = [Overrides()]
    tools = registry(plugin_dir, roles={"prf_m": "parent"}, overrides=lambda: cells[0])
    call, decision = tools.submit(
        request(label="x"), conversation_id="c", profile_id="prf_m", lang="fr", role=None
    )
    assert decision.decision is Decision.ALLOWED
    cells[0] = Overrides(profiles={("prf_m", "timers"): Decision.DENIED})
    assert (await tools.execute(call, decision, lang="fr")).status is ToolStatus.FAILED
    assert plugins.CALLS == []


def test_the_tools_offered_follow_a_changed_cell(plugin_dir: Path) -> None:
    cells = [Overrides()]
    tools = registry(plugin_dir, overrides=lambda: cells[0])
    assert "kitchen_timer" in {spec.name for spec in tools.specs(None)}
    closed = dict.fromkeys(((role, "timers") for role in get_args(Role)), Decision.DENIED)
    cells[0] = Overrides(roles=closed)
    assert "kitchen_timer" not in {spec.name for spec in tools.specs(None)}


async def test_stop_is_never_refused_by_a_changed_cell_nor_an_unreadable_table() -> None:
    # "Stop" is a hidden tool, decided on the table alone (M3-05).
    closed = Overrides(
        roles=dict.fromkeys(((r, "timers") for r in get_args(Role)), Decision.DENIED)
    )
    for after in (closed, None):
        cells: list[Overrides | None] = [Overrides()]
        tools = timers_registry(overrides=lambda cells=cells: cells[0])
        try:
            ((plugin_id, ring), *_) = await ring_of(tools)
            cells[0] = after  # closed for everyone, or unreadable, while it rings
            outcome = await tools.stop(
                plugin_id,
                [ring.ring_id],
                conversation_id="c",
                profile_id=None,
                lang="fr",
                role=None,
            )
            assert outcome is not None and outcome.status is ToolStatus.DONE
        finally:
            await tools.aclose()


# "resume" is Jarvis's own category, never a plugin's (its tests: `test_resume.py`).
GUEST_DENIED = sorted(
    c for c, row in DEFAULT_PERMISSIONS.items() if row["guest"] is Decision.DENIED and c != "resume"
)


@pytest.mark.parametrize("category", GUEST_DENIED)
async def test_a_guest_s_denied_call_is_refused_at_decision_and_again_at_execution(
    tmp_path: Path, category: str
) -> None:
    (tmp_path / "kitchen").mkdir()
    manifest = MANIFEST.replace("category: messages", f"category: {category}")
    (tmp_path / "kitchen" / "manifest.yaml").write_text(manifest, encoding="utf-8")
    tools = registry(tmp_path, roles={"visitor": "guest", "prf_camille": "parent"})
    call, decision = tools.submit(
        request("kitchen_secret", to="x"),
        conversation_id="conv_1",
        profile_id="visitor",
        lang="fr",
        role=None,
    )
    assert decision.decision is not Decision.ALLOWED
    # An allowed decision for this very call, as if `submit` had been wrong: `execute`
    # asks `policy` again, and the guest's call does not run.
    forged = ActionDecision(call_id=call.id, decision=Decision.ALLOWED, reason="", lang="fr")
    assert (await tools.execute(call, forged, lang="fr")).status is ToolStatus.FAILED
    assert plugins.CALLS == []
