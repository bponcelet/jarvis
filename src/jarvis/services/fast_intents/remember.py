"""Requests to remember, recognised without the model (ticket P-06).

A request asks to remember when it holds a phrase of `memory.remember_words`
("souviens-toi", "retiens", "note que"…), or when it is a plain yes (`intent.yes`) to
Jarvis's own offer, a previous answer holding a phrase of `memory.offer_words`
("Je peux noter ça si tu veux."). The fact itself is worded by the model
(`services.memory.extract`), then stored through `policy` and the registry.
"""

from __future__ import annotations

import uuid

from jarvis.services.memory.store import Scope
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.i18n import is_phrase, mentions

REMEMBER_TOOL = "memory_remember"


def asks_to_remember(question: str, lang: str, last_answer: str = "") -> bool:
    # "n'oublie pas de me rappeler ce soir de…" asks for a reminder (M2-07).
    outranked_by = ("memory.forget_words", "memory.not_remember_words", "reminder.ask_words")
    if mentions(question, "memory.remember_words", lang, outranked_by=outranked_by):
        # "ne retiens plus que…" asks to forget (M1-01b); "tu le retiendras pas" is no request.
        return True
    return is_phrase(question, "intent.yes", lang) and mentions(
        last_answer, "memory.offer_words", lang
    )


def remember_request(fact: str, scope: Scope = "household") -> ToolCallRequest:
    return ToolCallRequest(
        id=f"call_{uuid.uuid4().hex[:12]}",
        name=REMEMBER_TOOL,
        arguments={"fact": fact, "scope": scope},
    )
