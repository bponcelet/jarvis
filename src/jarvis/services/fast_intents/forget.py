""" "Oublie que…" without the model (ticket P-06; technical spec, section 4: fast path).

With the real model, a request to forget often got "J'ai oublié que…" written by the
model itself, without the tool call, and the fact stayed. So a request holding a word
of `memory.forget_words`, and no request to remember ("n'oublie pas que…"), that
designates known facts becomes a `memory.forget` call at once. It still goes through
`policy` and the registry (AGENTS rule 3). Anything else goes to the model.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from jarvis.services.memory.recall import match
from jarvis.services.memory.store import Fact
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.i18n import mentions

FORGET_TOOL = "memory_forget"


def forget_request(question: str, lang: str, facts: Sequence[Fact]) -> ToolCallRequest | None:
    if not mentions(question, "memory.forget_words", lang):
        return None
    if mentions(question, "memory.remember_words", lang) or not match(facts, question, lang):
        return None
    return ToolCallRequest(
        id=f"call_{uuid.uuid4().hex[:12]}", name=FORGET_TOOL, arguments={"fact": question}
    )
