"""Requests to remember, recognised without the model (ticket P-06)."""

from __future__ import annotations

import pytest

from jarvis.services.fast_intents.remember import asks_to_remember, remember_request
from jarvis.shared.i18n import t

OFFER = "D'accord. Je peux noter ça si tu veux."


@pytest.mark.parametrize(
    ("question", "last_answer", "expected"),
    [
        ("Souviens-toi que j'ai un chat qui s'appelle Moustache.", "", True),
        ("Retiens que la voisine s'appelle Claire.", "", True),
        ("Oui, note-le.", OFFER, True),
        ("Tu le retiendras ?", "", True),  # Ben's live session (M1-07)
        ("Vous vous en souviendrez ?", "", True),
        ("Tu le retiendras pas, de toute façon.", "", False),
        ("N'oublie pas de me rappeler ce soir de prendre mes médicaments.", "", False),  # M2-07
        ("N'oublie pas que mon frère arrive demain.", "", True),
        ("Tu t'en souviendras pas.", "", False),
        ("Tu le retiendras jamais.", "", False),
        ("Vous le retenez pas.", "", False),
        ("Tu les retiens plus.", "", False),
        ("Tu le retiendras, pas vrai ?", "", True),  # a tag question, not a negation
        ("Tu retiens, pas vrai ?", "", True),
        # Two phrases, each outranked by a different message: neither asks to remember.
        ("Ne retiens plus que le vélo est bleu, tu le retiendras pas.", "", False),
        ("Oui.", OFFER, True),  # a yes to Jarvis's offer
        ("Oui !", "Tu veux que je m'en souvienne ?", True),
        ("Oui.", t("memory.not_saved", "fr"), True),  # after a refused call (M1-07)
        ("Oui.", "Il fait beau demain.", False),  # a yes to something else
        ("Non merci.", OFFER, False),
        ("Mon frère arrive demain soir.", "", False),
        ("Ne retiens plus que je suis allergique aux noix.", "", False),  # to forget
        ("Oui, et il reste combien de temps sur les pâtes ?", OFFER, False),
    ],
)
def test_asks_to_remember(question: str, last_answer: str, expected: bool) -> None:
    assert asks_to_remember(question, "fr", last_answer) is expected


def test_english() -> None:
    assert asks_to_remember("Remember that my brother is called Tom.", "en")
    assert asks_to_remember("Yes please.", "en", "I can note that if you like.")
    assert not asks_to_remember("You won't remember it anyway.", "en")


def test_the_call() -> None:
    call = remember_request("tu as un chat")
    assert call.name == "memory_remember" and call.arguments == {
        "fact": "tu as un chat",
        "scope": "household",
    }
    assert call.id.startswith("call_") and call.id != remember_request("x").id
