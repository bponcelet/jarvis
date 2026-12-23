"""Simple memory (ticket P-06): "souviens-toi que…" and "oublie que…".

Local: facts stay in the house, in SQLite. Both tools confirm from the locales, with the
fact they stored or deleted, so the family hears exactly what Jarvis keeps (AGENTS rules
6 and 8). Forgetting needs no confirmation (technical spec, section 7). Facts reach the
model with each question (`services.memory.recall`), so there is no tool to list them.
Fact text is never logged, only fact ids.

Since M2-03 it runs in its own process (ADR 0018). It writes the fact store that the
memory service owns, the one exception to plugins keeping their own data; the recall
that builds each question's context stays in Jarvis.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from jarvis.services.memory.recall import is_sensitive, match, same
from jarvis.services.memory.store import FactStore, Scope
from jarvis.services.tool_hub.plugin import Handler, PluginServices, ToolContext, ToolOutcome
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

AMBIGUOUS_SHOWN = 3  # facts read out when several match
# Each one read out that long at most: the speech fits the result envelope (500
# characters) whatever the facts' length (review of M2-03).
AMBIGUOUS_CHARS = 120


class _Fact(BaseModel):
    fact: str = Field(min_length=1, max_length=300)


class _NewFact(_Fact):
    # A fact about the speaker themself is theirs (M3-04): kept under their profile and
    # offered to them only. Any other is the household's, offered to everyone.
    scope: Scope = "household"


def create(services: PluginServices) -> Mapping[str, Handler]:
    store = services.memory
    if store is None:
        if services.data_dir is None:  # in this process, the caller gives the store
            raise ValueError("the memory plugin needs the fact store")
        # Its own process (ADR 0018's exception): the memory service's file, with
        # SQLite's busy timeout of 5 s while Jarvis reads it.
        store = own = FactStore(services.config.memory.db_path)

        async def close() -> None:
            own.close()

        services.on_stop.append(close)

    async def remember(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        new = _NewFact.model_validate(arguments)
        text = _clean(new.fact)
        if not text:
            speech = t("tool.failed", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "empty fact", speech=speech)
        if is_sensitive(text):
            speech = t("memory.sensitive", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "refused: a number or a code", speech=speech)
        owner = context.profile_id if new.scope == "person" else None
        if new.scope == "person" and owner is None:  # a guest, or close voices: unknown
            speech = t("memory.not_identified", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "a person's fact, no profile", speech=speech)
        known = next(
            (
                fact
                for fact in store.visible_to(owner)
                if fact.profile_id == owner and same(fact.text, text, context.lang)
            ),
            None,
        )
        fact = known or store.add(text, context.lang, scope=new.scope, profile_id=owner)
        log.info("memory: fact %s %s", fact.id, "known" if known else "stored")
        speech = t("memory.saved", context.lang, fact=fact.text)
        # Its id, not its text, is what the action log keeps (M3-05).
        return ToolOutcome(ToolStatus.DONE, "fact stored", {"fact_id": fact.id}, speech)

    async def forget(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        text = _clean(_Fact.model_validate(arguments).fact)
        found = match(store.visible_to(context.profile_id), text, context.lang)  # never another's
        if not found:
            speech = t("memory.not_found", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "no such fact", speech=speech)
        if len(found) > 1:
            facts = " ; ".join(_short(fact.text) for fact in found[:AMBIGUOUS_SHOWN])
            speech = t("memory.ambiguous", context.lang, facts=facts)
            return ToolOutcome(ToolStatus.FAILED, f"{len(found)} facts match", speech=speech)
        (fact,) = found
        store.delete(fact.id)
        log.info("memory: fact %s deleted", fact.id)
        speech = t("memory.forgotten", context.lang, fact=fact.text)
        return ToolOutcome(ToolStatus.DONE, "fact deleted", {"fact_id": fact.id}, speech)

    return {"memory.remember": remember, "memory.forget": forget}


def _short(text: str) -> str:
    if len(text) <= AMBIGUOUS_CHARS:
        return text
    return text[: AMBIGUOUS_CHARS - 1].rsplit(" ", 1)[0] + "…"


def _clean(text: str) -> str:
    """One line, without the final punctuation: the fact is read back inside a sentence."""
    return " ".join(text.split()).rstrip(" .!?;")


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (M2-03)
    from jarvis.services.tool_hub.serve import main

    main("memory", create)
