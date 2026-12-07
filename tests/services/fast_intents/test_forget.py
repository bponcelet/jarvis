"""'Oublie que…' without the model (ticket P-06)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from jarvis.services.fast_intents.forget import forget_request
from jarvis.services.memory.store import Fact

FACTS = [
    Fact(id="fact_1", text="ton frère s'appelle Antoine", lang="fr", created_at=datetime.now(UTC)),
    Fact(id="fact_2", text="le chat s'appelle Moustache", lang="fr", created_at=datetime.now(UTC)),
    Fact(id="fact_3", text="tu es allergique aux noix", lang="fr", created_at=datetime.now(UTC)),
    Fact(id="fact_4", text="la lessive se fait le samedi", lang="fr", created_at=datetime.now(UTC)),
]


@pytest.mark.parametrize(
    "question",
    [
        "Oublie que mon frère s'appelle Antoine.",
        "Jarvis, oublie que le chat s'appelle Moustache !",
        "oublie ce que tu sais sur le chat",
        # Ben's session after P-09: the question went to the model, which said
        # "Oui, j'ai oublié le nom de votre chat." and deleted nothing.
        "Est-ce que tu peux oublier mon chat ?",
        "Pouvez-vous effacer ce que vous savez sur mon frère ?",
        "Supprime ce que tu sais sur le chat.",
        "Tu peux laisser tomber ce que je t'ai dit sur mon chat ?",
        "Ne garde plus rien sur mon chat, d'accord ?",
        # The tool-calling suite (M1-01b): "retiens" inside "ne retiens plus" asked to
        # remember; "nom" did not match "s'appelle"; "passer l'éponge" was not a way to forget.
        "Ne retiens plus que je suis allergique aux noix",
        "Oublie le nom de mon chat",
        "Passe l'éponge sur le nom de mon chat",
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
        "Supprime le minuteur des pâtes.",  # no fact about it
        # A timer, not a fact, even when a fact shares its words (the tool-calling suite).
        "Supprime le minuteur de la lessive",
        "Laisse tomber l'alarme de la lessive",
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
