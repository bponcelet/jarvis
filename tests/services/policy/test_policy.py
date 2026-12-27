"""`policy` decides on every tool call (AGENTS rule 3; technical spec, section 7)."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from jarvis.services.policy.policy import (
    DEFAULT_PERMISSIONS,
    KEYBOARD,
    GrantRefused,
    Overrides,
    Policy,
)
from jarvis.services.tool_hub.manifest import ToolManifest, load_manifests
from jarvis.shared.events import Decision, Role, ToolCall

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


SPEC = Path(__file__).resolve().parents[3] / "docs" / "technical-spec.md"
ROLES = ("parent", "adult", "teen", "child", "guest")
# How each cell of the spec's table is decided until its tool exists (M3-05). A cell
# the spec gains must be added here: a spec edit forces a decision in the code.
CELLS = {
    "Allowed": Decision.ALLOWED,
    "Allowed, filtered content": Decision.ALLOWED,  # with M3-09's filter
    "Own": Decision.ALLOWED,
    "Needs parent approval": Decision.NEEDS_APPROVAL,
    "Approval on phone": Decision.NEEDS_APPROVAL,
    "Denied": Decision.DENIED,
    "Busy slots only": Decision.DENIED,  # until M4's tool
    "Lights and music": Decision.DENIED,  # until V2 splits the category
    "Lights": Decision.DENIED,
    "Own, if a parent enables it": Decision.DENIED,  # V2
}


def spec_table() -> dict[str, dict[str, Decision]]:
    """The rows of the spec's permission table (section 7) that name category ids."""
    section = SPEC.read_text("utf-8").split("## 7. ")[1].split("\n## ")[0]
    table: dict[str, dict[str, Decision]] = {}
    rows = [line.strip() for line in section.splitlines() if line.strip().startswith("|")]
    for line in rows[2:]:  # after the header and its separator
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        ids = re.findall(r"`(\w+)`", cells[0])
        assert len(cells) == 6 and ids, f"a row without its category ids, or cells: {line}"
        for category in ids:
            assert category not in table, category
            table[category] = {
                role: CELLS[cell] for role, cell in zip(ROLES, cells[1:], strict=True)
            }
    return table


SPEC_TABLE = spec_table()


@pytest.mark.parametrize(
    ("role", "category", "expected"),
    [(role, category, cells[role]) for category, cells in SPEC_TABLE.items() for role in ROLES],
)
def test_the_permission_table(role: str, category: str, expected: Decision) -> None:
    policy = Policy(roles={"member": role})  # type: ignore[dict-item]
    assert policy.decide(call("member"), tool(category)).decision is expected


def test_the_table_has_a_row_for_every_category_and_no_other() -> None:
    assert set(DEFAULT_PERMISSIONS) == set(SPEC_TABLE)


def test_the_spec_s_table_is_read_whole() -> None:
    assert len(SPEC_TABLE) == 15 and "control" in SPEC_TABLE and "memory" in SPEC_TABLE
    assert "resume" in SPEC_TABLE


def test_every_bundled_tool_finds_its_row_and_is_offered() -> None:
    # A new tool's category must be a row some role may use, or the tool is never
    # offered, never named among Jarvis's abilities (ADR 0017), and never runs.
    for manifest in load_manifests():
        for spec in manifest.tools:
            assert spec.category in DEFAULT_PERMISSIONS, (manifest.id, spec.name)
            assert spec.hidden or Policy().offers(spec), (manifest.id, spec.name)


def test_an_unknown_category_is_denied() -> None:
    decision = Policy().decide(call(), tool("teleportation"))
    assert decision.decision is Decision.DENIED and "teleportation" in decision.reason


def test_an_irreversible_action_always_needs_a_confirmation() -> None:
    decision = Policy().decide(call(), tool(side_effect="irreversible"))
    assert decision.decision is Decision.NEEDS_CONFIRMATION and decision.grant_ids == []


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
    assert not policy.offers(tool("calendar_other"))  # no role may: busy slots come in M4
    assert policy.offers(tool("purchases")) and policy.offers(tool("calendar_family"))
    assert policy.decide(call(profile_id="visitor"), tool("messages")).decision is Decision.DENIED


def test_the_role_of_a_call_without_a_profile_is_the_one_the_orchestrator_set() -> None:
    policy = Policy(roles={"prf_kid": "child"})
    assert policy.role(None) == "parent"  # the keyboard, until M3-05
    assert policy.role(None, "guest") == "guest"
    assert policy.role("prf_kid", "parent") == "child"  # a member's own role wins
    assert policy.role("prf_unknown") == "guest"  # erased, or never a profile


# --- Overrides (M3-05) -----------------------------------------------------------------


def test_a_role_s_cell_changed_by_a_parent_applies_to_that_role_only() -> None:
    overrides = Overrides(roles={("child", "lists"): Decision.DENIED})
    policy = Policy(roles={"kid": "child", "teen": "teen"}, overrides=lambda: overrides)
    assert policy.decide(call("kid"), tool("lists")).decision is Decision.DENIED
    assert policy.decide(call("teen"), tool("lists")).decision is Decision.ALLOWED


def test_a_profile_s_cell_prevails_over_its_role_s() -> None:
    overrides = Overrides(
        roles={("teen", "home"): Decision.ALLOWED},
        profiles={("prf_one", "home"): Decision.DENIED},
    )
    policy = Policy(roles={"prf_one": "teen", "prf_two": "teen"}, overrides=lambda: overrides)
    assert policy.decide(call("prf_one"), tool("home")).decision is Decision.DENIED
    assert policy.decide(call("prf_two"), tool("home")).decision is Decision.ALLOWED
    # A turn without a profile (a guest) never takes a member's cell.
    guest = Overrides(profiles={("prf_one", "lists"): Decision.ALLOWED})
    assert (
        Policy(overrides=lambda: guest, default_role="guest").decide(call(), tool("lists")).decision
        is Decision.DENIED
    )


def test_an_irreversible_action_still_needs_its_confirmation_once_allowed() -> None:
    overrides = Overrides(roles={("teen", "calendar_family"): Decision.ALLOWED})
    policy = Policy(roles={"t": "teen"}, overrides=lambda: overrides)
    decision = policy.decide(call("t"), tool("calendar_family", side_effect="irreversible"))
    assert decision.decision is Decision.NEEDS_CONFIRMATION


def test_unreadable_overrides_deny_every_call_and_offer_nothing() -> None:
    policy = Policy(overrides=lambda: None)
    decision = policy.decide(call(), tool("timers"))
    assert decision.decision is Decision.DENIED and "unreadable" in decision.reason
    assert not policy.offers(tool("timers"))


def test_a_cell_opened_for_one_member_makes_the_tool_offered() -> None:
    overrides = Overrides(profiles={("prf_one", "calendar_other"): Decision.ALLOWED})
    policy = Policy(roles={"prf_one": "parent"}, overrides=lambda: overrides)
    assert policy.offers(tool("calendar_other"))
    assert not Policy(roles={"prf_one": "parent"}).offers(tool("calendar_other"))


def test_jarvis_s_own_calls_are_decided_on_the_table_alone() -> None:
    # Stop, export, erase (hidden tools): no cell, and no unreadable table, refuses them.
    hidden = ToolManifest.model_validate(
        {"name": "kitchen.stop", "description": "x", "category": "timers", "hidden": True,
         "side_effect": "reversible", "parameters": PARAMETERS}
    )  # fmt: skip
    closed = Overrides(roles={("parent", "timers"): Decision.DENIED})
    for cells in (closed, None):
        policy = Policy(overrides=lambda cells=cells: cells)
        assert policy.decide(call(), hidden).decision is Decision.ALLOWED
        assert policy.decide(call(), tool("timers")).decision is Decision.DENIED


def test_a_member_s_cell_is_ignored_while_the_roles_are_unreadable() -> None:
    # The roles fail closed (every profile a guest): a member's own cell must not reopen it.
    cells = Overrides(profiles={("prf_one", "home"): Decision.ALLOWED})
    policy = Policy(roles={}, overrides=lambda: cells)  # prf_one unknown: unreadable roles
    assert policy.decide(call("prf_one"), tool("home")).decision is Decision.DENIED


def test_a_cell_stored_for_a_fixed_category_is_ignored() -> None:
    # Stopping is never refused: a `control` cell written before the refusal changes nothing.
    cells = Overrides(
        roles={("child", "control"): Decision.DENIED},
        profiles={("prf_one", "control"): Decision.DENIED},
    )
    policy = Policy(roles={"prf_one": "parent", "kid": "child"}, overrides=lambda: cells)
    for profile_id in ("prf_one", "kid"):
        expected = DEFAULT_PERMISSIONS["control"][policy.role(profile_id)]
        assert policy.decide(call(profile_id), tool("control")).decision is expected


def test_no_cell_lets_anyone_but_a_parent_lift_the_pause() -> None:
    # "Reprends" is a parent's (M3-07): a cell opening it to a child changes nothing.
    cells = Overrides(
        roles={("child", "resume"): Decision.ALLOWED, ("guest", "resume"): Decision.ALLOWED},
        profiles={("kid", "resume"): Decision.ALLOWED},
    )
    policy = Policy(roles={"kid": "child", "mum": "parent"}, overrides=lambda: cells)
    assert policy.decide(call("kid"), tool("resume")).decision is Decision.DENIED
    assert policy.decide(call("mum"), tool("resume")).decision is Decision.ALLOWED


def test_a_fixed_category_stays_offered_whatever_the_cells() -> None:
    roles = ("parent", "adult", "teen", "child", "guest")
    cells = Overrides(roles={(role, "control"): Decision.DENIED for role in roles})
    assert Policy(overrides=lambda: cells).offers(tool("control"))


def test_a_cell_for_an_unknown_id_offers_nothing() -> None:
    cells = Overrides(profiles={("prf_gone", "calendar_other"): Decision.ALLOWED})
    assert not Policy(roles={"prf_one": "parent"}, overrides=lambda: cells).offers(
        tool("calendar_other")
    )


class _Unreadable(dict[str, Role]):
    """Roles that are unreadable when read whole, though a key still reads (a race)."""

    def current(self) -> None:
        return None


def test_roles_unreadable_when_read_whole_give_no_member_its_cell() -> None:
    cells = Overrides(profiles={("prf_one", "calendar_other"): Decision.ALLOWED})
    policy = Policy(roles=_Unreadable(prf_one="parent"), overrides=lambda: cells)
    assert policy.decide(call("prf_one"), tool("calendar_other")).decision is Decision.DENIED
    assert not policy.offers(tool("calendar_other"))


def test_the_keyboard_is_a_parent_whatever_the_default_role() -> None:
    policy = Policy(roles={"prf_kid": "child"}, default_role="guest")  # voiceprints exist
    assert policy.role(KEYBOARD) == "parent"
    assert policy.decide(call(KEYBOARD), tool("calendar_family")).decision is Decision.ALLOWED


# --- Grants (M3-06) ----------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def irreversible(category: str = "lists") -> ToolManifest:
    return tool(category, side_effect="irreversible")


def labelled(label: str = "courses", profile_id: str | None = None) -> ToolCall:
    return ToolCall(
        conversation_id="conv_1", profile_id=profile_id, tool="kitchen.timer",
        arguments={"label": label}, lang="fr",
    )  # fmt: skip


def test_a_yes_is_a_grant_bound_to_that_very_call() -> None:
    policy, asked = Policy(roles={"prf_other": "parent"}), labelled()
    grant = policy.grant(asked, "confirmation")
    decision = policy.decide(asked, irreversible())
    assert decision.decision is Decision.ALLOWED and decision.grant_ids == [grant.id]
    assert policy.decide(asked, irreversible()).decision is Decision.ALLOWED  # not used up
    # Another call, other arguments or another person: the grant does not hold.
    for other in (
        labelled(),
        asked.model_copy(update={"arguments": {"label": "autre"}}),
        asked.model_copy(update={"profile_id": "prf_other"}),
        asked.model_copy(update={"tool": "kitchen.other"}),
    ):
        assert policy.decide(other, irreversible()).decision is Decision.NEEDS_CONFIRMATION


def test_a_grant_is_used_once_when_the_call_runs() -> None:
    policy, asked = Policy(), labelled()
    policy.grant(asked, "confirmation")
    decision = policy.decide(asked, irreversible())
    assert policy.use(decision.grant_ids)
    assert not policy.use(decision.grant_ids)  # twice: refused
    assert policy.decide(asked, irreversible()).decision is Decision.NEEDS_CONFIRMATION


def test_a_grant_expires() -> None:
    clock = Clock()
    policy, asked = Policy(clock=clock), labelled()
    policy.grant(asked, "confirmation", ttl_s=30)
    clock.now += 31
    assert policy.decide(asked, irreversible()).decision is Decision.NEEDS_CONFIRMATION
    assert not policy.use([policy.grant(asked, "confirmation", ttl_s=0).id])


def test_a_call_that_needs_both_steps_runs_only_with_both() -> None:
    held = {**DEFAULT_PERMISSIONS, "purchases": dict.fromkeys(ROLES, Decision.NEEDS_APPROVAL)}
    policy, asked = Policy(permissions=held), labelled()
    purchase = irreversible("purchases")
    assert policy.decide(asked, purchase).decision is Decision.NEEDS_CONFIRMATION  # first
    confirmed = policy.grant(asked, "confirmation")
    assert policy.decide(asked, purchase).decision is Decision.NEEDS_APPROVAL  # not alone
    approved = policy.grant(asked, "approval")
    decision = policy.decide(asked, purchase)
    assert decision.decision is Decision.ALLOWED
    assert sorted(decision.grant_ids) == sorted([confirmed.id, approved.id])


def test_a_grant_never_opens_a_denied_call_nor_skips_none() -> None:
    policy, asked = Policy(roles={"prf_kid": "child"}), labelled(profile_id="prf_kid")
    policy.grant(asked, "confirmation")
    assert policy.decide(asked, irreversible("email")).decision is Decision.DENIED
    forget = policy.decide(labelled(), irreversible("memory"))  # forgetting: at once
    assert forget.decision is Decision.ALLOWED and forget.grant_ids == []


def test_a_grant_of_another_step_does_not_hold() -> None:
    policy, asked = Policy(), labelled()
    policy.grant(asked, "approval")  # an approval is not the person's yes
    assert policy.decide(asked, irreversible()).decision is Decision.NEEDS_CONFIRMATION


def test_use_needs_each_grant_once_and_at_least_one() -> None:
    policy, asked = Policy(), labelled()
    grant = policy.grant(asked, "confirmation", given_by="prf_one")
    assert grant.given_by == "prf_one"
    assert not policy.use([])
    assert policy.use([grant.id, grant.id])  # the same grant named twice: used once
    assert not policy.usable([grant.id])


def test_any_argument_hashes_even_a_lone_surrogate() -> None:
    policy = Policy()
    odd = labelled(label="\ud800")  # valid JSON from the model, not encodable as UTF-8
    policy.grant(odd, "confirmation")
    assert policy.decide(odd, irreversible()).decision is Decision.ALLOWED


def test_the_grant_lifetime_is_configurable() -> None:
    clock = Clock()
    policy, asked = Policy(clock=clock, grant_ttl_s=600), labelled()
    policy.grant(asked, "confirmation")
    clock.now += 300  # a parent's approval may take minutes (M3-08)
    assert policy.decide(asked, irreversible()).decision is Decision.ALLOWED


# "Stop everything" (M3-07): pending confirmations and approvals become denied.


def test_halt_revokes_every_grant() -> None:
    policy, asked = Policy(), labelled()
    grant = policy.grant(asked, "confirmation")
    approval = policy.grant(asked, "approval")
    assert policy.halt() == 2
    assert policy.decide(asked, irreversible()).decision is Decision.NEEDS_CONFIRMATION
    assert not policy.usable([grant.id]) and not policy.use([grant.id, approval.id])


def test_a_grant_for_a_call_made_before_the_halt_is_refused() -> None:
    # A late yes, or a parent's approval coming after "stop everything" (M3-08): denied.
    halted = datetime(2026, 12, 26, 9, 0, tzinfo=UTC)
    policy = Policy(wall_clock=lambda: halted)
    before = labelled().model_copy(update={"created_at": halted - timedelta(seconds=1)})
    after = labelled().model_copy(update={"created_at": halted + timedelta(seconds=1)})
    policy.halt()
    with pytest.raises(GrantRefused, match="stop everything"):
        policy.grant(before, "approval")
    assert policy.grant(after, "confirmation").call_id == after.id  # a new request: as before


def test_a_call_waiting_at_the_halt_is_refused_whatever_the_clock_says() -> None:
    # Third review of M3-07 PR 2: a clock set back between the call and the halt makes
    # the call look newer; it waited for its yes when everything stopped, so it stays
    # denied. Told by `policy` itself, not by the wall clock.
    stamp = datetime(2026, 12, 26, 9, 0, 5, tzinfo=UTC)
    policy = Policy(wall_clock=lambda: stamp - timedelta(seconds=3))
    asked = labelled().model_copy(update={"created_at": stamp})
    decision = policy.decide(asked, tool(side_effect="irreversible"))
    assert decision.decision is Decision.NEEDS_CONFIRMATION
    policy.halt()
    with pytest.raises(GrantRefused, match="stop everything"):
        policy.grant(asked, "confirmation")


def test_renew_makes_a_yes_last_through_a_parent_s_wait() -> None:
    # M3-08: a yes that waits for a parent's approval lasts as long as that wait.
    now = [0.0]
    policy = Policy(clock=lambda: now[0])
    first, other = call(), call()
    grant = policy.grant(first, "confirmation")
    kept = policy.grant(other, "confirmation")
    assert policy.renew(first, "confirmation", ttl_s=600.0)
    now[0] = 300.0
    assert policy.usable([grant.id]) and not policy.usable([kept.id])  # only that call's
    assert not policy.renew(first, "approval", ttl_s=600.0)  # no grant of that step


def test_renew_finds_nothing_used_expired_or_halted() -> None:
    now = [0.0]
    policy = Policy(clock=lambda: now[0])
    used, expired, halted = call(), call(), call()
    policy.use([policy.grant(used, "confirmation").id])
    policy.grant(expired, "confirmation")
    now[0] = 61.0
    assert not policy.renew(used, "confirmation", ttl_s=600.0)
    assert not policy.renew(expired, "confirmation", ttl_s=600.0)
    policy.grant(halted, "confirmation")
    policy.halt()
    assert not policy.renew(halted, "confirmation", ttl_s=600.0)
