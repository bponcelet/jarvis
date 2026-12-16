"""`policy` decides on every tool call (AGENTS rule 3; technical spec, section 7)."""

from __future__ import annotations

import pytest

from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.shared.events import Decision, ToolCall

PARAMETERS = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}


def tool(category: str = "timers", side_effect: str = "reversible") -> ToolManifest:
    return ToolManifest.model_validate(
        {"name": "kitchen.timer", "description": "x", "category": category,
         "side_effect": side_effect, "parameters": PARAMETERS}
    )  # fmt: skip


def call(profile_id: str | None = None) -> ToolCall:
    return ToolCall(
        conversation_id="conv_1", profile_id=profile_id, tool="kitchen.timer", lang="fr"
    )


def test_the_prototype_household_member_is_a_parent() -> None:
    request = call()
    decision = Policy().decide(request, tool())
    assert decision.decision is Decision.ALLOWED and decision.call_id == request.id


@pytest.mark.parametrize(
    ("role", "category", "expected"),
    [
        ("guest", "timers", Decision.ALLOWED),  # guests may set timers
        ("guest", "info", Decision.ALLOWED),
        ("child", "timers", Decision.ALLOWED),
        ("guest", "messages", Decision.DENIED),
        ("child", "memory", Decision.ALLOWED),
        ("guest", "memory", Decision.DENIED),  # the family's memory is not for visitors
        ("child", "lists", Decision.ALLOWED),  # shared lists: the whole family (M2-05)
        ("guest", "lists", Decision.DENIED),  # guests: timers only (spec, section 7)
        ("child", "alarms", Decision.ALLOWED),
        ("guest", "alarms", Decision.DENIED),  # nor someone's wake-up (M2-06)
        ("child", "reminders", Decision.ALLOWED),
        ("guest", "reminders", Decision.DENIED),  # nor someone's reminders (M2-07)
    ],
)
def test_the_permission_table(role: str, category: str, expected: Decision) -> None:
    policy = Policy(roles={"visitor": role})  # type: ignore[dict-item]
    assert policy.decide(call("visitor"), tool(category)).decision is expected


def test_an_unknown_category_is_denied() -> None:
    decision = Policy().decide(call(), tool("teleportation"))
    assert decision.decision is Decision.DENIED and "teleportation" in decision.reason


def test_an_irreversible_action_always_needs_a_confirmation() -> None:
    decision = Policy().decide(call(), tool(side_effect="irreversible"))
    assert decision.decision is Decision.NEEDS_APPROVAL


def test_forgetting_a_memory_needs_no_confirmation() -> None:
    # Spec, section 7: forgetting goes the privacy-protecting way (P-06).
    decision = Policy().decide(call(), tool("memory", side_effect="irreversible"))
    assert decision.decision is Decision.ALLOWED


def test_every_role_is_offered_the_same_tools() -> None:
    # M3-04: whoever speaks, the model sees every tool some role may use; `decide`
    # judges the call. A tool no role may use is never offered.
    policy = Policy(roles={"visitor": "guest"})
    assert policy.offers(tool("timers")) and policy.offers(tool("messages"))
    assert not policy.offers(tool("no_such_category"))
    assert policy.decide(call(profile_id="visitor"), tool("messages")).decision is Decision.DENIED


def test_the_role_of_a_call_without_a_profile_is_the_one_the_orchestrator_set() -> None:
    policy = Policy(roles={"prf_kid": "child"})
    assert policy.role(None) == "parent"  # the keyboard, until M3-05
    assert policy.role(None, "guest") == "guest"
    assert policy.role("prf_kid", "parent") == "child"  # a member's own role wins
    assert policy.role("prf_unknown") == "guest"  # erased, or never a profile
