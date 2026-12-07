"""'Oublie que…' without the model (ticket P-06)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from jarvis.services.fast_intents.forget import forget_request
from jarvis.services.memory.store import Fact

FACTS = [
    Fact(id="fact_1", text="ton frère s'appelle Antoine", lang="fr", created_at=datetime.now(UTC)),
    Fact(id="fact_2", text="le chat s'appelle Moustache", lang="fr", created_at=datetime.now(UTC)),
]


@pytest.mark.parametrize(
    "question",
    [
        "Oublie que mon frère s'appelle Antoine.",
        "Jarvis, oublie que le chat s'appelle Moustache !",
        "oublie ce que tu sais sur le chat",
    ],
)
def test_a_request_to_forget_a_known_fact_becomes_a_tool_call(question: str) -> None:
    request = forget_request(question, "fr", FACTS)
    assert request is not None
    assert request.name == "memory_forget" and request.arguments == {"fact": question}
    assert request.id.startswith("call_")


@pytest.mark.parametrize(
    "question",
    [
        "N'oublie pas que le dentiste est mardi.",  # a request to remember
        "J'ai oublié mes clés, tu sais où elles sont ?",  # "oublié" is not "oublie"
        "Oublie que la voisine s'appelle Claire.",  # no such fact: the model answers
        "Comment s'appelle mon frère ?",
    ],
)
def test_anything_else_goes_to_the_model(question: str) -> None:
    assert forget_request(question, "fr", FACTS) is None


def test_english() -> None:
    facts = [
        Fact(id="f", text="your brother is called Tom", lang="en", created_at=datetime.now(UTC))
    ]
    assert forget_request("Forget that my brother is called Tom.", "en", facts) is not None
    assert forget_request("Don't forget that my brother is called Tom.", "en", facts) is None
