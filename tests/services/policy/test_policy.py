"""`policy` decides on every tool call (AGENTS rule 3; technical spec, section 7)."""

from __future__ import annotations

import pytest

from jarvis.services.policy.policy import DEFAULT_PERMISSIONS, Policy
from jarvis.services.tool_hub.manifest import ToolManifest, load_manifests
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


# The spec's table (section 7), by category id (M3-05), written out again here: a
# change to `DEFAULT_PERMISSIONS` must be a change to this table too. A: allowed,
# P: needs approval, D: denied; columns: parent, adult, teen, child, guest.
SPEC_TABLE = {
    "info": "AAAAA",  # a child's: with M3-09's filter
    "timers": "AAAAA",  # guests: timers only
    "alarms": "AAAAD",
    "reminders": "AAAAD",
    "lists": "AAAAD",
    "messages": "AAAAD",
    "memory": "AAAAD",
    "calendar_own": "AAAAD",
    "calendar_family": "AAPPD",  # teens and children: a parent's approval
    "calendar_other": "DDDDD",  # busy slots only: denied until M4's tool
    "home": "AADDD",  # lights and music, lights: denied until V2 splits it
    "email": "AADDD",  # a teen's, if a parent enables it: V2
    "purchases": "PPDDD",  # approval on the phone
    "control": "AAAAA",  # stop everything
}
CELLS = {"A": Decision.ALLOWED, "P": Decision.NEEDS_APPROVAL, "D": Decision.DENIED}
ROLES = ("parent", "adult", "teen", "child", "guest")


@pytest.mark.parametrize(
    ("role", "category", "expected"),
    [
        (role, category, CELLS[cells[index]])
        for category, cells in SPEC_TABLE.items()
        for index, role in enumerate(ROLES)
    ],
)
def test_the_permission_table(role: str, category: str, expected: Decision) -> None:
    policy = Policy(roles={"member": role})  # type: ignore[dict-item]
    assert policy.decide(call("member"), tool(category)).decision is expected


def test_the_table_has_a_row_for_every_category_and_no_other() -> None:
    assert set(DEFAULT_PERMISSIONS) == set(SPEC_TABLE)


def test_every_bundled_tool_finds_its_row() -> None:
    # A new tool's category must be a row of the table, or every call to it is denied.
    for manifest in load_manifests():
        for spec in manifest.tools:
            assert spec.category in DEFAULT_PERMISSIONS, (manifest.id, spec.name)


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
