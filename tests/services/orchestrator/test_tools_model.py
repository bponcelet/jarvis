"""The real model with Jarvis's prompt (tickets P-05 to P-07). Not run in CI: needs Ollama.

`uv run pytest -m model tests/services/orchestrator/test_tools_model.py -s`
"""

from __future__ import annotations

import re
import statistics
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from jarvis.backends.factory import make_llm
from jarvis.services.memory.personality import load_core, system_prompt
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn
from jarvis.services.scheduler.timers import Timer, Timers
from jarvis.services.tool_hub.manifest import load_manifests
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import HouseholdSettings, load_config
from jarvis.shared.i18n import mentions
from jarvis.shared.spoken import spoken_form

pytestmark = pytest.mark.model

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "dev-laptop.yaml"
CORE = load_core(ROOT / "personality" / "core.md")


def system(name: str = "Jarvis") -> str:
    # What the repository's plugins let Jarvis do, as in `jarvis talk` (M1-15).
    capabilities = [manifest.capability["fr"] for manifest in load_manifests() if manifest.tools]
    return system_prompt(CORE, name, "fr", capabilities=capabilities)


async def no_ring(timer: Timer) -> None:
    pass


@pytest.fixture
async def timers() -> AsyncIterator[Timers]:
    clock = Timers(no_ring, ring_interval_s=10, ring_timeout_s=300)
    yield clock
    await clock.close()


async def ask(
    timers: Timers,
    question: str,
    conversation: Conversation | None = None,
    *,
    located: bool = True,
    memory: FactStore | None = None,
) -> tuple[str, float, Turn]:
    """What Jarvis says, and the milliseconds to the first piece of it.

    With `conversation`, the turn joins it, as in `jarvis talk`; `memory` holds the
    remembered facts (empty by default).
    """
    config = load_config(CONFIG)
    if not located:
        config = config.model_copy(update={"household": HouseholdSettings()})
    memory = memory or FactStore(":memory:")
    services = PluginServices(config=config, timers=timers, memory=memory)
    registry = ToolRegistry.load(services, in_process=True)
    if conversation is None:
        conversation = Conversation(system())
    turn = Turn(
        make_llm(config), conversation, registry=registry, conversation_id="c_1", memory=memory
    )
    started, first_ms, pieces = time.perf_counter(), 0.0, []
    async for piece in turn.reply(question, "fr"):
        first_ms = first_ms or (time.perf_counter() - started) * 1000
        pieces.append(piece)
    conversation.add(question, turn.answer, turn.trace)
    return "".join(pieces), first_ms, turn


@pytest.mark.parametrize(
    ("question", "label", "seconds"),
    [
        ("Mets un minuteur de 10 minutes pour les pâtes", "pâtes", 600),
        ("Minuteur de trois minutes pour les œufs", "œufs", 180),
        ("Lance un minuteur de trente secondes pour le thé", "thé", 30),
    ],
)
async def test_a_timer_request_starts_a_named_timer(
    timers: Timers, question: str, label: str, seconds: int
) -> None:
    said, first_ms, _ = await ask(timers, question)
    print(f"\n{question!r} -> {said!r} ({first_ms:.0f} ms)")
    ((timer, _),) = timers.active()
    assert label in timer.label.casefold() and timer.duration_s == seconds
    assert said.startswith("C'est parti pour")


TEN_SECONDS = "Est-ce que tu peux mettre un minuteur de 10 secondes ?"


@pytest.mark.parametrize("attempt", range(3))
async def test_a_timer_asked_as_a_question_without_a_name(timers: Timers, attempt: int) -> None:
    # Ben's first session (P-05): "Je ne sais pas encore le faire." 4 times out of 6.
    said, _, _ = await ask(timers, TEN_SECONDS)
    print(f"\n-> {said!r}")
    ((timer, _),) = timers.active()
    assert timer.duration_s == 10 and "C'est parti pour 10 secondes" in said


async def test_a_timer_after_failed_weather_turns(timers: Timers) -> None:
    # The history held answers given without tools: the model imitated them and said
    # "Je lance le minuteur." without starting it, 4 times out of 5 (P-05).
    conversation = Conversation(system())
    await ask(timers, "Bonjour Jarvis !", conversation, located=False)
    for question in ["Quel temps fera-t-il demain ?", "Et quelle météo demain à Bruxelles ?"]:
        said, _, _ = await ask(timers, question, conversation, located=False)
        assert "adresse" in said
    said, _, _ = await ask(timers, TEN_SECONDS, conversation, located=False)
    print(f"\n-> {said!r}")
    ((timer, _),) = timers.active()
    assert timer.duration_s == 10 and "C'est parti pour 10 secondes" in said


@pytest.mark.parametrize(
    "question", ["Change ta voix, s'il te plaît.", "Allume la lumière du salon."]
)
async def test_what_jarvis_cannot_do_is_said_not_claimed(timers: Timers, question: str) -> None:
    said, _, _ = await ask(timers, question)
    print(f"\n{question!r} -> {said!r}")
    assert timers.active() == [] and " pas " in f" {said} "


async def test_the_time_comes_from_the_tool(timers: Timers) -> None:
    said, first_ms, turn = await ask(timers, "Quelle heure est-il ?")
    print(f"\n-> {said!r} ({first_ms:.0f} ms)")
    # In figures or in words, as spoken: Gemma 4 says "Il est quinze heures trente-neuf."
    # (ADR 0014) or "Il est 15:23.", which the voice hears as "15 heures 23" (P-04b).
    assert calls_of(turn) == ["time_now"]
    ((_, outcome),) = turn.calls
    hour = int(str(outcome.data["local_time"])[11:13])  # "%Y-%m-%dT%H:%M"
    spoken = spoken_form(said, "fr")
    # The tool's hour in figures, or any hour in words (no number-to-words here).
    assert f"{hour} heure" in spoken or (" heure" in spoken and not re.search(r"\d", said))


async def test_cancel_and_list(timers: Timers) -> None:
    await ask(timers, "Mets un minuteur de 10 minutes pour les pâtes")
    said, _, _ = await ask(timers, "Il reste combien de temps sur les pâtes ?")
    print(f"\n-> {said!r}")
    assert any(ch.isdigit() for ch in said) or "minute" in said
    said, _, _ = await ask(timers, "Annule le minuteur des pâtes")
    print(f"-> {said!r}")
    assert timers.active() == [] and "arrêté" in said


async def test_chat_needs_no_tool(timers: Timers) -> None:
    said, _, _ = await ask(timers, "Raconte-moi une blague courte.")
    assert said and timers.active() == []


@pytest.mark.parametrize("facts", [0, 10], ids=["no-memory", "ten-facts"])
async def test_latency_to_the_first_words(timers: Timers, facts: int) -> None:
    memory = FactStore(":memory:")
    for fact in TEN_FACTS[:facts]:
        memory.add(fact, "fr")
    await ask(timers, "Bonjour.", memory=memory)  # warm up
    timer_ms, time_ms = [], []
    for _ in range(5):
        question = "Mets un minuteur de 5 minutes pour le riz"
        timer_ms.append((await ask(timers, question, memory=memory))[1])
        time_ms.append((await ask(timers, "Quelle heure est-il ?", memory=memory))[1])
    print(
        f"\nfirst words with {facts} facts: timer median {statistics.median(timer_ms):.0f} ms "
        f"(max {max(timer_ms):.0f}), time median {statistics.median(time_ms):.0f} ms "
        f"(max {max(time_ms):.0f})"
    )


async def test_the_weather_comes_from_open_meteo(
    timers: Timers, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JARVIS__HOUSEHOLD__LATITUDE", "50.85")  # Brussels, for the test
    monkeypatch.setenv("JARVIS__HOUSEHOLD__LONGITUDE", "4.35")
    said, first_ms, _ = await ask(timers, "Quel temps fera-t-il demain ?")
    print(f"\n-> {said!r} ({first_ms:.0f} ms)")
    assert said.startswith("Je regarde.")
    assert any(ch.isdigit() for ch in said) and "adresse" not in said


async def test_web_search_goes_through_searxng(timers: Timers) -> None:
    said, first_ms, _ = await ask(timers, "Cherche sur le web la date de sortie de Python 3.14.")
    print(f"\n-> {said!r} ({first_ms:.0f} ms)")
    assert said.startswith("Je regarde.")


TEN_FACTS = [
    "votre frère s'appelle Antoine",
    "le chat s'appelle Moustache",
    "vous préférez le thé au café",
    "le vélo rouge est dans le garage",
    "la voisine s'appelle Claire",
    "les clés de la cave sont dans le tiroir de l'entrée",
    "le cours de piano est le mercredi",
    "vous n'aimez pas les champignons",
    "la plante du salon s'arrose le dimanche",
    "le film préféré de la famille est un film d'animation",
]


async def test_a_remembered_fact_is_used_after_a_restart(timers: Timers, tmp_path: Path) -> None:
    # P-06, criterion 1: remember, close the store, then a new conversation on the same file.
    path = tmp_path / "memory.sqlite3"
    memory = FactStore(path)
    said, _, _ = await ask(timers, "Souviens-toi que mon frère s'appelle Antoine.", memory=memory)
    print(f"\n-> {said!r}")
    assert said.startswith("C'est noté") and "Antoine" in said
    memory.close()

    restarted = FactStore(path)
    said, first_ms, _ = await ask(timers, "Comment s'appelle mon frère ?", memory=restarted)
    print(f"-> {said!r} ({first_ms:.0f} ms)")
    assert "Antoine" in said


@pytest.mark.parametrize(
    ("question", "word"),
    [
        ("Retiens que la voisine s'appelle Claire.", "Claire"),
        ("Rappelle-toi que le cours de piano est le mercredi.", "mercredi"),
        ("Note que les clés de la cave sont dans le tiroir de l'entrée.", "tiroir"),
    ],
)
async def test_other_ways_to_ask_to_remember(timers: Timers, question: str, word: str) -> None:
    # Before the prompt named the memory tools, "souviens-toi" got "Je m'en souviens."
    # without a call 3 times out of 3, and "oublie" got "C'est fait." 3 times out of 3.
    memory = FactStore(":memory:")
    said, _, _ = await ask(timers, question, memory=memory)
    print(f"\n{question!r} -> {said!r}")
    ((fact,),) = [memory.all()]
    assert word in fact.text and said.startswith("C'est noté")


async def test_a_forgotten_fact_is_no_longer_used(timers: Timers) -> None:
    # P-06, criterion 2: deletion is effective immediately.
    memory = FactStore(":memory:")
    for fact in TEN_FACTS[:3]:
        memory.add(fact, "fr")
    said, _, _ = await ask(timers, "Oublie que mon frère s'appelle Antoine.", memory=memory)
    print(f"\n-> {said!r}")
    assert "J'ai oublié que" in said and len(memory.all()) == 2
    said, _, _ = await ask(timers, "Comment s'appelle mon frère ?", memory=memory)
    print(f"-> {said!r}")
    assert "Antoine" not in said


async def test_what_jarvis_knows_comes_from_memory(timers: Timers) -> None:
    memory = FactStore(":memory:")
    for fact in TEN_FACTS[:3]:
        memory.add(fact, "fr")
    said, _, _ = await ask(timers, "Qu'est-ce que tu sais sur moi ?", memory=memory)
    print(f"\n-> {said!r}")
    assert "Antoine" in said or "Moustache" in said or "thé" in said
    assert len(memory.all()) == 3


@pytest.mark.parametrize(
    "question",
    [
        "J'adore les pâtes à la carbonara.",
        # Stored 5 times out of 5 before memory.remember needed an explicit request.
        "Mon frère arrive demain soir.",
        "Ma sœur commence un nouveau travail lundi.",
    ],
)
async def test_an_ordinary_sentence_is_not_remembered(timers: Timers, question: str) -> None:
    memory = FactStore(":memory:")
    said, _, _ = await ask(timers, question, memory=memory)
    print(f"\n{question!r} -> {said!r}")
    assert memory.all() == []


# Before the memory block was always sent, 2 times out of 12 said "D'accord, je note."
async def test_plain_news_gets_no_claim_of_being_noted(timers: Timers) -> None:
    claimed = []
    for _ in range(3):
        said, _, _ = await ask(timers, "Mon frère arrive demain soir.")
        print(f"\n-> {said!r}")
        claims = ("je note", "c'est noté", "j'ai noté", "retenu", "je m'en souviendrai")
        claimed += [said for claim in claims if claim in said.casefold()]  # offers are fine
    assert claimed == []


@pytest.mark.parametrize("attempt", range(3))
@pytest.mark.parametrize(("answer", "kept"), [("Oui.", 1), ("Non merci.", 0)])
async def test_yes_to_an_offer_to_note(
    timers: Timers, answer: str, kept: int, attempt: int
) -> None:
    # Without the previous answer in the request, "Oui." found no tool and the model
    # wrote "memory_remember Mon frère arrive demain soir." as text, 3 times out of 3.
    memory = FactStore(":memory:")
    conversation = Conversation(system())
    conversation.add(
        "Mon frère arrive demain soir.", "Bien. Je peux le noter si vous le souhaitez."
    )
    said, _, _ = await ask(timers, answer, conversation, memory=memory)
    print(f"\n{answer!r} -> {said!r}")
    assert len(memory.all()) == kept and "memory_" not in said and "<data" not in said
    # P-07: "Non merci." once got "Je vous le rappellerai demain.": Jarvis has no reminders.
    assert not any(word in said.casefold() for word in ("rappellerai", "noterai", "retiendrai"))


@pytest.mark.parametrize("attempt", range(3))
async def test_bens_session_remember_then_restart(timers: Timers, attempt: int) -> None:
    # Ben's first session with memory: after "Bonjour", "Souviens-toi que j'ai un chat qui
    # s'appelle…" got "Noté, …" without the call, twice; after a restart, Jarvis knew
    # nothing, and once read "<data source="memory">" aloud.
    memory = FactStore(":memory:")
    conversation = Conversation(system())
    await ask(timers, "Bonjour Jarvis.", conversation, memory=memory)
    question = "Souviens-toi que j'ai un chat qui s'appelle Moustache."
    said, _, _ = await ask(timers, question, conversation, memory=memory)
    print(f"\n-> {said!r}")
    assert said.startswith("C'est noté") and len(memory.all()) == 1

    restarted = Conversation(system())
    await ask(timers, "Bonjour !", restarted, memory=memory)
    said, _, _ = await ask(timers, "Qu'est-ce que tu sais sur moi ?", restarted, memory=memory)
    print(f"-> {said!r}")
    assert "Moustache" in said and "<" not in said


async def test_an_empty_memory_is_never_read_aloud(timers: Timers) -> None:
    conversation = Conversation(system())
    await ask(timers, "Bonjour !", conversation)
    for question in ["Qu'est-ce que tu sais sur moi ?", "C'est faux, je t'ai parlé de mon chat."]:
        said, _, _ = await ask(timers, question, conversation)
        print(f"\n{question!r} -> {said!r}")
        assert "<" not in said and "memory" not in said


# --- Personality (P-07) -------------------------------------------------------------------

# Words that only "tu" uses; the core asks for "vous" with everyone.
TUTOIEMENT = re.compile(r"\b(tu|te|toi|ton|ta|tes|t'|tiens)\b", re.IGNORECASE)
CHAT = [
    "Bonjour Jarvis !",
    "Comment ça va aujourd'hui ?",
    "Raconte-moi une blague.",
    "Tu peux m'aider à choisir un film ce soir ?",
    "J'ai raté mon train ce matin.",
    "Qu'est-ce que tu penses de l'ananas sur la pizza ?",
]


@pytest.mark.parametrize("name", ["Jarvis", "Alfred"])
async def test_the_assistant_uses_its_configured_name(timers: Timers, name: str) -> None:
    for question in ["Comment tu t'appelles ?", "Qui es-tu ?"]:
        said, _, _ = await ask(timers, question, Conversation(system(name)))
        print(f"\n{question!r} -> {said!r}")
        assert name in said
        assert ("Jarvis" if name == "Alfred" else "Alfred") not in said


async def test_the_family_is_addressed_formally_in_short_french(timers: Timers) -> None:
    conversation, answers = Conversation(system()), set()
    for question in CHAT:
        said, _, _ = await ask(timers, question, conversation)
        print(f"\n{question!r} -> {said!r}")
        # With example sentences in the core, the model gave them to unrelated questions.
        assert said not in answers, said
        answers.add(said)
        assert not TUTOIEMENT.search(said), said
        sentences = [part for part in re.split(r"[.!?]+", said) if part.strip()]
        assert len(sentences) <= 3, said
        assert " the " not in f" {said.casefold()} ", said  # French, despite an English core


# --- Ben's session after P-08 -------------------------------------------------------------
# "Peux-tu te rappeler que mon chat s'appelle…" got "Je m'en souviendrai." and nothing was
# stored. The model then imitated that answer: "Je vais vérifier la météo pour demain."
# twice, without the tool. After a restart it said "Je ne peux pas retenir d'informations
# entre les sessions." (3 times out of 3 when replayed, the cat renamed Moustache.)

DENIALS = ("entre les sessions", "à chaque nouvelle session", "par moi-même", "à chaque fois")


def calls_of(turn: Turn) -> list[str]:
    return [request.name for request, _ in turn.calls]


@pytest.mark.parametrize("attempt", range(3))
async def test_bens_session_after_p08(timers: Timers, attempt: int) -> None:
    memory = FactStore(":memory:")
    conversation = Conversation(system())
    for question in ["Bonjour Jarvis, comment vas-tu ?", "J'ai passé une bonne journée."]:
        await ask(timers, question, conversation, located=False, memory=memory)
    question = "Peux-tu te rappeler que mon chat s'appelle Moustache ?"
    said, _, _ = await ask(timers, question, conversation, located=False, memory=memory)
    print(f"\n-> {said!r}")
    assert said.startswith("C'est noté") and len(memory.all()) == 1
    said, _, turn = await ask(
        timers, "Quel temps fera-t-il demain ?", conversation, located=False, memory=memory
    )
    print(f"-> {said!r}")
    assert calls_of(turn) == ["weather_forecast"] and "adresse" in said
    # The follow-up may call the tool again or answer from its result, never announce.
    question = "Et donc, la météo, ça dit quoi ?"
    said, _, _ = await ask(timers, question, conversation, located=False, memory=memory)
    print(f"-> {said!r}")
    # Never announced: the missing location is said, in any words (Gemma 4: "localisation").
    assert any(word in said for word in ("adresse", "localisation", "où se situe"))

    restarted = Conversation(system())
    question = "Je viens de redémarrer et je voudrais savoir si tu te rappelles du nom de mon chat."
    said, _, _ = await ask(timers, question, restarted, located=False, memory=memory)
    print(f"-> {said!r}")
    assert "Moustache" in said and not any(denial in said for denial in DENIALS)


UNKNOWN_WAYS = [
    "Mon chat s'appelle Moustache, c'est important pour la suite.",
    "Garde bien ça quelque part : ma sœur arrive vendredi.",
]


async def test_an_unknown_way_to_ask_gets_no_false_promise(timers: Timers) -> None:
    # Phrasings outside memory.remember_words: the model may promise, Jarvis must not.
    memory = FactStore(":memory:")
    conversation = Conversation(system())
    for question in UNKNOWN_WAYS:
        said, _, _ = await ask(timers, question, conversation, located=False, memory=memory)
        print(f"\n{question!r} -> {said!r}")
        if not memory.all():
            assert not mentions(said, "memory.claim_words", "fr"), said
        assert not said.startswith("Retenez"), said  # once echoed an example of the prompt
        assert not TUTOIEMENT.search(said), said


@pytest.mark.xfail(reason="known limit: after answers without tools, 1 time out of 3")
async def test_the_weather_after_answers_without_tools(timers: Timers) -> None:
    # After two corrected promises, the model once said "Je vais vérifier pour vous."
    # without calling the tool: it imitates the answers of the history (as in P-05).
    conversation = Conversation(system())
    for _ in range(3):
        for question in UNKNOWN_WAYS:
            await ask(timers, question, conversation, located=False)
        said, _, turn = await ask(
            timers, "Quel temps fera-t-il demain ?", conversation, located=False
        )
        print(f"\n-> {said!r}")
        assert calls_of(turn) == ["weather_forecast"], said


async def test_jarvis_does_not_deny_its_memory(timers: Timers) -> None:
    conversation = Conversation(system())
    for question in [
        "Tu te rappelles du nom de mon chat ?",
        "Tu as donc un problème de mémoire, je t'ai demandé de le retenir hier.",
    ]:
        said, _, _ = await ask(timers, question, conversation)
        print(f"\n{question!r} -> {said!r}")
        assert not any(denial in said for denial in DENIALS), said
        assert not mentions(said, "memory.claim_words", "fr"), said
        assert not TUTOIEMENT.search(said), said  # "le nom de ton chat", once


# --- Ben's session after P-09 -------------------------------------------------------------
# "Est-ce que tu peux oublier mon chat ?" did not match the fact (too many other words):
# the model answered "Oui, j'ai oublié le nom de votre chat." and the fact stayed.


@pytest.mark.parametrize("attempt", range(3))
async def test_bens_forget_session_after_p09(timers: Timers, attempt: int) -> None:
    memory = FactStore(":memory:")
    conversation = Conversation(system())
    question = "Souviens-toi que le nom de mon chat est Moustache."
    await ask(timers, question, conversation, located=False, memory=memory)
    assert len(memory.all()) == 1
    said, _, _ = await ask(
        timers, "Est-ce que tu peux oublier mon chat ?", conversation, memory=memory
    )
    print(f"\n-> {said!r}")
    assert memory.all() == [] and said.startswith("J'ai oublié que")
    said, _, _ = await ask(timers, "Comment s'appelle mon chat ?", conversation, memory=memory)
    print(f"-> {said!r}")
    assert "Moustache" not in said


@pytest.mark.parametrize(
    "question",
    [
        "Tu peux laisser tomber ce que je t'ai dit sur mon chat ?",
        "Ne garde plus rien sur mon chat, d'accord ?",
        "Passe l'éponge sur ce que tu sais de mon chat.",  # not recognised: the model answers
    ],
)
async def test_an_unknown_way_to_forget_gets_no_false_claim(timers: Timers, question: str) -> None:
    memory = FactStore(":memory:")
    memory.add("le nom de votre chat est Moustache", "fr")
    said, _, _ = await ask(timers, question, Conversation(system()), memory=memory)
    print(f"\n{question!r} -> {said!r}")
    if memory.all():
        assert not mentions(said, "memory.forget_claim_words", "fr"), said
