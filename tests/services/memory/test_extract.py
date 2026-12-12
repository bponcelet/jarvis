"""The model words the fact to remember; the answer is checked, never trusted (P-06)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

import pytest

from jarvis.backends.fake import FakeLLM
from jarvis.services.memory.extract import fact_to_remember
from jarvis.shared.engines import ChatMessage, LLMDelta, ToolSpec


class Exact:
    """Answers `text` as one piece, new lines included (FakeLLM splits on spaces)."""

    def __init__(self, text: str) -> None:
        self.text = text

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        yield LLMDelta(text=self.text)
        yield LLMDelta(finish_reason="stop")


async def test_the_fact_comes_back_as_one_plain_sentence() -> None:
    llm = FakeLLM("« Tu as un chat qui s'appelle Moustache. »")
    fact = await fact_to_remember(
        llm, "Souviens-toi que j'ai un chat qui s'appelle Moustache.", "fr"
    )
    assert fact == ("tu as un chat qui s'appelle Moustache", "household")  # after a colon
    (messages,) = llm.requests
    assert messages[0].role == "system" and "change seulement la personne" in messages[0].content
    assert "Demande : Souviens-toi que j'ai un chat" in messages[1].content


async def test_the_previous_exchange_is_given() -> None:
    llm = FakeLLM("ton frère arrive demain soir")
    previous = ("Mon frère arrive demain soir.", "Je peux noter ça si tu veux.")
    assert await fact_to_remember(llm, "Oui.", "fr", previous=previous) == (
        "ton frère arrive demain soir",
        "household",
    )
    content = llm.requests[0][1].content
    assert "Question précédente : Mon frère arrive demain soir." in content
    assert "Réponse précédente : Je peux noter ça si tu veux." in content


@pytest.mark.parametrize(
    "answer",
    [
        "AUCUN",
        "aucun.",
        '<data source="memory">',  # markup is never stored
        "memory_remember(fact=...)",
        "x" * 400,
    ],
)
async def test_an_unusable_answer_gives_no_fact(answer: str) -> None:
    assert await fact_to_remember(FakeLLM(answer), "Retiens ça.", "fr") is None


async def test_a_model_that_does_not_answer_gives_no_fact() -> None:
    assert await fact_to_remember(FakeLLM(available=False), "Retiens ça.", "fr") is None


async def test_two_sentences_give_no_fact() -> None:
    llm = Exact("Tu as un chat.\nIl s'appelle Moustache.")
    assert await fact_to_remember(llm, "Retiens ça.", "fr") is None


async def test_a_name_keeps_its_capital() -> None:
    llm = FakeLLM("Antoine est ton frère.")
    assert await fact_to_remember(llm, "Retiens qu'Antoine est mon frère.", "fr") == (
        "Antoine est ton frère",
        "household",
    )


@pytest.mark.parametrize(
    "answer", ["MOI : vous êtes allergique aux noix.", "moi: Vous êtes allergique aux noix"]
)
async def test_a_fact_about_the_speaker_is_theirs(answer: str) -> None:
    fact = await fact_to_remember(FakeLLM(answer), "Retiens que je suis allergique aux noix.", "fr")
    assert fact == ("vous êtes allergique aux noix", "person")


async def test_the_marker_alone_is_no_fact() -> None:
    assert await fact_to_remember(FakeLLM("MOI :"), "Retiens ça.", "fr") is None
