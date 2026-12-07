"""Simple memory (ticket P-06): "souviens-toi que…" and "oublie que…".

Local: facts stay in the house, in SQLite. Both tools confirm from the locales, with the
fact they stored or deleted, so the family hears exactly what Jarvis keeps (AGENTS rules
6 and 8). Forgetting needs no confirmation (technical spec, section 7). Facts reach the
model with each question (`services.memory.recall`), so there is no tool to list them.
Fact text is never logged, only fact ids.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from jarvis.services.memory.recall import is_sensitive, match, same
from jarvis.services.tool_hub.plugin import Handler, PluginServices, ToolContext, ToolOutcome
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

AMBIGUOUS_SHOWN = 3  # facts read out when several match


class _Fact(BaseModel):
    fact: str = Field(min_length=1, max_length=300)


def create(services: PluginServices) -> Mapping[str, Handler]:
    store = services.memory
    if store is None:
        raise ValueError("the memory plugin needs the fact store")

    async def remember(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        text = _clean(_Fact.model_validate(arguments).fact)
        if not text:
            speech = t("tool.failed", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "empty fact", speech=speech)
        if is_sensitive(text):
            speech = t("memory.sensitive", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "refused: a number or a code", speech=speech)
        known = next((fact for fact in store.all() if same(fact.text, text, context.lang)), None)
        fact = known or store.add(text, context.lang)
        log.info("memory: fact %s %s", fact.id, "known" if known else "stored")
        speech = t("memory.saved", context.lang, fact=fact.text)
        return ToolOutcome(ToolStatus.DONE, "fact stored", speech=speech)

    async def forget(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        text = _clean(_Fact.model_validate(arguments).fact)
        found = match(store.all(), text, context.lang)
        if not found:
            speech = t("memory.not_found", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "no such fact", speech=speech)
        if len(found) > 1:
            facts = " ; ".join(fact.text for fact in found[:AMBIGUOUS_SHOWN])
            speech = t("memory.ambiguous", context.lang, facts=facts)
            return ToolOutcome(ToolStatus.FAILED, f"{len(found)} facts match", speech=speech)
        (fact,) = found
        store.delete(fact.id)
        log.info("memory: fact %s deleted", fact.id)
        speech = t("memory.forgotten", context.lang, fact=fact.text)
        return ToolOutcome(ToolStatus.DONE, "fact deleted", speech=speech)

    return {"memory.remember": remember, "memory.forget": forget}


def _clean(text: str) -> str:
    """One line, without the final punctuation: the fact is read back inside a sentence."""
    return " ".join(text.split()).rstrip(" .!?;")
