"""A child's questions get answers fit for their age (ticket M3-09, F10): a rule from the
locales goes with the question, like the facts, for the child role only, and never in
the system prompt, so that the prompt cache holds (M3-04)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest

from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn import Turn, rule_block
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ChatMessage, LLMDelta, ToolSpec
from jarvis.shared.events import Role
from jarvis.shared.i18n import t

RULE = rule_block(t("child.rule", "fr"))
ROLES: dict[str, Role] = {
    "prf_kid": "child",
    "prf_teen": "teen",
    "prf_adult": "adult",
    "prf_mum": "parent",
}


class Model:
    """Answers each round with one sentence; records what it received."""

    def __init__(self) -> None:
        self.requests: list[list[ChatMessage]] = []

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        self.requests.append(list(messages))
        yield LLMDelta(text="D'accord.")
        yield LLMDelta(finish_reason="stop")


def registry(roles: dict[str, Role] | None = None) -> ToolRegistry:
    return ToolRegistry(Policy(roles=ROLES if roles is None else roles), [])


async def ask(
    model: Model,
    conversation: Conversation,
    question: str,
    *,
    lang: str = "fr",
    tools: ToolRegistry | None = None,
    **speaker: Any,
) -> None:
    current = Turn(
        model,
        conversation,
        registry=registry() if tools is None else tools,
        conversation_id="c",
        **speaker,
    )
    async for _ in current.reply(question, lang):
        pass
    conversation.add(question, current.answer)  # as Talk keeps the exchange


async def test_a_child_s_question_comes_with_the_rule() -> None:
    model = Model()
    await ask(model, Conversation(system="s"), "C'est quoi la guerre ?", profile_id="prf_kid")
    question = model.requests[0][-1]
    assert question.role == "user"
    assert question.content == f"{RULE}\n\nC'est quoi la guerre ?"
    assert question.content.startswith('<rule source="jarvis">\n')


async def test_the_rule_is_in_the_child_s_language() -> None:
    model = Model()
    await ask(model, Conversation(system="s"), "What is war?", lang="en", profile_id="prf_kid")
    assert model.requests[0][-1].content.startswith(rule_block(t("child.rule", "en")))
    assert t("child.rule", "en") != t("child.rule", "fr")


@pytest.mark.parametrize(
    "speaker",
    [
        {"profile_id": "prf_teen"},
        {"profile_id": "prf_adult"},
        {"profile_id": "prf_mum"},
        {"profile_id": "prf_unknown"},  # a guest
        {"role": "guest"},  # a voice not recognised (Ben's decision: unfiltered)
        {},  # nobody enrolled: the default role
    ],
)
async def test_no_one_but_a_child_gets_the_rule(speaker: dict[str, Any]) -> None:
    model = Model()
    await ask(model, Conversation(system="s"), "C'est quoi la guerre ?", **speaker)
    assert model.requests[0][-1].content == "C'est quoi la guerre ?"


async def test_a_child_s_role_from_close_voices_counts_too() -> None:
    # No profile, the role alone (M3-04: close voices of the same role).
    model = Model()
    await ask(model, Conversation(system="s"), "C'est quoi la guerre ?", role="child")
    assert model.requests[0][-1].content.startswith(RULE)


async def test_a_voice_that_says_child_gets_the_rule_whatever_the_profile() -> None:
    # Review of PR 103: the safe side. Roles unreadable read as a guest's; a child's
    # voice still says child.
    model = Model()
    await ask(model, Conversation(system="s"), "Bonjour", profile_id="prf_mum", role="child")
    unreadable = registry({})
    await ask(model, Conversation(system="s"), "Bonjour", tools=unreadable,
              profile_id="prf_kid", role="child")  # fmt: skip
    assert all(request[-1].content.startswith(RULE) for request in model.requests)


async def test_a_child_profile_gets_the_rule_whatever_the_voice_said() -> None:
    model = Model()
    await ask(model, Conversation(system="s"), "Bonjour", profile_id="prf_kid", role="parent")
    assert model.requests[0][-1].content.startswith(RULE)


async def test_the_role_is_read_at_each_turn() -> None:
    # A parent set a member's role to child from the keyboard: the next turn follows.
    model, roles = Model(), dict(ROLES)
    conversation, tools = Conversation(system="s"), registry(roles)
    await ask(model, conversation, "Bonjour", tools=tools, profile_id="prf_teen")
    roles["prf_teen"] = "child"
    await ask(model, conversation, "Et toi ?", tools=tools, profile_id="prf_teen")
    assert model.requests[0][-1].content == "Bonjour"
    assert model.requests[1][-1].content.startswith(RULE)


async def test_the_rule_never_reaches_the_system_prompt_nor_the_history() -> None:
    model, conversation = Model(), Conversation(system="s")
    await ask(model, conversation, "Bonjour", profile_id="prf_kid")
    await ask(model, conversation, "Et toi ?", profile_id="prf_kid")
    second = model.requests[1]
    assert second[0] == ChatMessage(role="system", content="s")
    assert [m.content for m in second[1:-1] if m.role == "user"] == ["Bonjour"]
    assert second[-1].content == f"{RULE}\n\nEt toi ?"


async def test_without_a_registry_the_role_given_decides() -> None:
    model = Model()
    current = Turn(
        model, Conversation(system="s"), registry=None, conversation_id="c", role="child"
    )
    async for _ in current.reply("Bonjour", "fr"):
        pass
    assert model.requests[0][-1].content.startswith(RULE)


def test_the_rule_is_no_data_block_and_names_no_assistant() -> None:
    # Data blocks are never instructions (AGENTS rule 5): the rule is Jarvis's own, and
    # the assistant's name is the household's choice (`assistant_name`).
    for lang in ("fr", "en"):
        rule = t("child.rule", lang)
        assert "<" not in rule and "Jarvis" not in rule
