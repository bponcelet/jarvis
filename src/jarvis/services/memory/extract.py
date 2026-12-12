"""The fact a request asks Jarvis to remember, in one sentence (ticket P-06).

In Ben's first session with memory, the model answered "Noté, ton chat s'appelle…"
without calling the tool, twice out of twice. So when a request asks to remember, the
orchestrator stores the fact itself, and the model is only asked to word it: one short
sentence in the second person ("j'ai un chat" becomes "tu as un chat"), or a fixed word
(`memory.extract_none`) when there is nothing to remember. The answer is checked, never
trusted: anything that does not look like one plain sentence is dropped.
"""

from __future__ import annotations

import logging

from jarvis.services.memory.store import Scope
from jarvis.shared.engines import ChatMessage, EngineUnavailableError, LLMClient
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

MAX_FACT_CHARS = 300
# Straight, French and curly quotes, and spaces.
_QUOTES = "\"' " + "".join(map(chr, (0x00AB, 0x00BB, 0x201C, 0x201D, 0x2018, 0x2019)))


async def fact_to_remember(
    llm: LLMClient, request: str, lang: str, *, previous: tuple[str, str] = ("", "")
) -> tuple[str, Scope] | None:
    """The fact to keep and its scope, or None when there is none or the model answer
    is unusable. The model marks a fact about the speaker themself (who they are, what
    they like, their health, their work: `memory.extract_person`) as the person's; any
    other is the household's ("le chat s'appelle Moustache"), as before M3-04.

    `previous`: the last question and answer, for "Oui, note-le." after an offer.
    """
    asked, answered = previous
    messages = [
        ChatMessage(role="system", content=t("memory.extract_prompt", lang)),
        ChatMessage(
            role="user",
            content=t(
                "memory.extract_input",
                lang,
                question=asked or "-",
                answer=answered or "-",
                request=request,
            ),
        ),
    ]
    pieces = []
    try:
        async for delta in llm.stream_chat(messages, temperature=0.0, max_tokens=80):
            if delta.text:
                pieces.append(delta.text)
    except EngineUnavailableError:
        log.warning("memory: the model could not word the fact")
        return None
    return _checked("".join(pieces), lang)


def _checked(text: str, lang: str) -> tuple[str, Scope] | None:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    line = lines[0].strip(_QUOTES)
    scope: Scope = "household"
    head, colon, rest = line.partition(":")  # "MOI : …", "moi: …"
    if (
        colon
        and head.strip().casefold() == t("memory.extract_person", lang).rstrip(" :").casefold()
    ):
        line, scope = rest.strip(), "person"
    fact = _sentence(line, lang)
    return (fact, scope) if fact is not None else None


def _sentence(line: str, lang: str) -> str | None:
    fact = line.strip(_QUOTES).rstrip(" .!;").strip(_QUOTES)
    if not fact or len(fact) > MAX_FACT_CHARS or any(char in fact for char in "<>{}[]_"):
        return None
    if fact.casefold() == t("memory.extract_none", lang).casefold():
        return None
    # Read back after a colon: "C'est noté : tu as…", but "Antoine est…" keeps its capital.
    first = fact.split()[0]
    if first.casefold() in _lower_words(lang):
        fact = first.casefold() + fact[len(first) :]
    return fact


def _lower_words(lang: str) -> frozenset[str]:
    return frozenset(t("memory.stop_words", lang).casefold().split())
