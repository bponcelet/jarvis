"""The memory plugin (ticket P-06): remember and forget, confirmed from the locales."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import ValidationError

from jarvis.plugins.memory import create
from jarvis.services.memory.store import FactStore
from jarvis.services.tool_hub.plugin import Handler, PluginServices, ToolContext
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.events import ToolStatus

CONTEXT = ToolContext(call_id="call_1", conversation_id="c_1", profile_id=None, lang="fr")
FACT = "ton frère s'appelle Antoine"


@pytest.fixture
def store() -> FactStore:
    return FactStore(":memory:")


@pytest.fixture
def tools(store: FactStore) -> dict[str, Handler]:
    config = JarvisConfig(llm=LLMSettings(model="m"))
    return dict(create(PluginServices(config=config, memory=store)))


async def call(tools: dict[str, Handler], name: str, **arguments: Any) -> Any:
    return await tools[name](arguments, CONTEXT)


def texts(store: FactStore) -> list[str]:
    return [fact.text for fact in store.all()]


async def test_remember_stores_the_fact_and_says_it_back(
    tools: dict[str, Handler], store: FactStore
) -> None:
    outcome = await call(tools, "memory.remember", fact=f"  {FACT}. ")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == f"C'est noté : {FACT}."
    assert texts(store) == [FACT]
    assert store.all()[0].lang == "fr"


async def test_the_same_fact_is_kept_once(tools: dict[str, Handler], store: FactStore) -> None:
    await call(tools, "memory.remember", fact=FACT)
    outcome = await call(tools, "memory.remember", fact="Ton frère s'appelle Antoine !")
    assert outcome.status is ToolStatus.DONE
    assert texts(store) == [FACT]


async def test_numbers_and_codes_are_not_kept(tools: dict[str, Handler], store: FactStore) -> None:
    outcome = await call(tools, "memory.remember", fact="le code de l'alarme est 482913")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je préfère ne pas retenir de numéros ni de codes."
    assert store.all() == []


async def test_forget_deletes_at_once_and_says_what(
    tools: dict[str, Handler], store: FactStore
) -> None:
    store.add(FACT, "fr")
    store.add("le vélo est bleu", "fr")
    outcome = await call(tools, "memory.forget", fact="Antoine est ton frère")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == f"J'ai oublié que {FACT}."
    assert texts(store) == ["le vélo est bleu"]


async def test_forget_without_a_match(tools: dict[str, Handler], store: FactStore) -> None:
    store.add(FACT, "fr")
    outcome = await call(tools, "memory.forget", fact="le chat s'appelle Moustache")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je ne trouve rien de tel dans ce que je sais."
    assert texts(store) == [FACT]


async def test_an_ambiguous_forget_deletes_nothing_and_asks(
    tools: dict[str, Handler], store: FactStore
) -> None:
    store.add("ta fille aime le jazz", "fr")
    store.add("ta fille aime le rock", "fr")
    outcome = await call(tools, "memory.forget", fact="ta fille aime")
    assert outcome.status is ToolStatus.FAILED
    assert len(store.all()) == 2
    assert outcome.speech == (
        "Plusieurs souvenirs correspondent : ta fille aime le rock ; ta fille aime le jazz. "
        "Lequel dois-je oublier ?"
    )


async def test_an_ambiguous_forget_of_long_facts_fits_the_result_envelope(
    tools: dict[str, Handler], store: FactStore
) -> None:
    # Over stdio, a speech beyond 500 characters would be lost (review of M2-03).
    for sport in ("le tennis", "le football", "la natation"):
        store.add(f"ta fille aime {sport} " + "et beaucoup d'autres choses encore " * 7, "fr")
    outcome = await call(tools, "memory.forget", fact="ta fille aime beaucoup d'autres choses")
    assert outcome.status is ToolStatus.FAILED and outcome.speech is not None
    assert len(outcome.speech) <= 500 and outcome.speech.count("…") == 3


async def test_an_empty_fact_is_invalid(tools: dict[str, Handler]) -> None:
    with pytest.raises(ValidationError):
        await call(tools, "memory.remember", fact="")


async def test_fact_text_is_never_logged(
    tools: dict[str, Handler], store: FactStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    await call(tools, "memory.remember", fact=FACT)
    await call(tools, "memory.forget", fact=FACT)
    assert "Antoine" not in caplog.text
    assert "fact_" in caplog.text  # ids only


def test_the_plugin_needs_the_store() -> None:
    config = JarvisConfig(llm=LLMSettings(model="m"))
    with pytest.raises(ValueError, match="memory"):
        create(PluginServices(config=config))


# A person's facts (M3-04)


def as_speaker(profile_id: str | None) -> ToolContext:
    return ToolContext(call_id="call_1", conversation_id="c_1", profile_id=profile_id, lang="fr")


async def test_a_fact_about_the_speaker_is_kept_under_their_profile(
    tools: dict[str, Handler], store: FactStore
) -> None:
    arguments = {"fact": "vous êtes allergique aux noix", "scope": "person"}
    outcome = await tools["memory.remember"](arguments, as_speaker("prf_a"))
    assert outcome.status is ToolStatus.DONE
    (fact,) = store.all()
    assert (fact.scope, fact.profile_id) == ("person", "prf_a")


async def test_without_a_recognised_voice_a_person_s_fact_is_not_kept(
    tools: dict[str, Handler], store: FactStore
) -> None:
    arguments = {"fact": "vous êtes allergique aux noix", "scope": "person"}
    outcome = await tools["memory.remember"](arguments, as_speaker(None))
    assert outcome.status is ToolStatus.FAILED and store.all() == []
    assert outcome.speech == "Je ne reconnais pas votre voix : je ne peux pas retenir ça pour vous."


async def test_one_member_s_fact_is_never_another_s_nor_a_guest_s(store: FactStore) -> None:
    store.add("le chat s'appelle Moustache", "fr")
    store.add("vous êtes allergique aux noix", "fr", scope="person", profile_id="prf_a")
    store.add("vous aimez le jazz", "fr", scope="person", profile_id="prf_b")
    seen = {who: {f.text for f in store.visible_to(who)} for who in ("prf_a", "prf_b", None)}
    assert seen["prf_a"] == {"le chat s'appelle Moustache", "vous êtes allergique aux noix"}
    assert seen["prf_b"] == {"le chat s'appelle Moustache", "vous aimez le jazz"}
    assert seen[None] == {"le chat s'appelle Moustache"}  # a guest: household facts only


async def test_a_member_cannot_forget_another_s_fact(
    tools: dict[str, Handler], store: FactStore
) -> None:
    store.add("vous êtes allergique aux noix", "fr", scope="person", profile_id="prf_a")
    arguments = {"fact": "allergique aux noix"}
    outcome = await tools["memory.forget"](arguments, as_speaker("prf_b"))
    assert outcome.status is ToolStatus.FAILED and len(store.all()) == 1
    outcome = await tools["memory.forget"](arguments, as_speaker("prf_a"))
    assert outcome.status is ToolStatus.DONE and store.all() == []


async def test_the_same_words_from_two_members_are_two_facts(
    tools: dict[str, Handler], store: FactStore
) -> None:
    arguments = {"fact": "vous aimez le jazz", "scope": "person"}
    for who in ("prf_a", "prf_b", "prf_a"):
        await tools["memory.remember"](arguments, as_speaker(who))
    assert sorted(fact.profile_id or "" for fact in store.all()) == ["prf_a", "prf_b"]
