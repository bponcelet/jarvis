"""Decisions on tool calls (AGENTS rule 3; technical spec, section 7; ticket P-05).

The model is offered the tools `offers` lets through, the same whoever speaks (M3-04),
and every call is decided here for the speaker's role, then checked once more at
execution: a model error or manipulation is never enough to trigger an action.

The role of a call: a member's comes fresh from their profile (`roles`, which may change
at runtime), at decision and again at execution. A call with no profile uses the role
the orchestrator set (`ToolCall.role`: a guest, or the less privileged of two close
voices, M3-04), else the default role. The `jarvis` commands decide as `KEYBOARD`, a
parent, and are logged under that id (M3-05). An id that is not a known profile
(erased, or never one) is a guest. The table below is the spec's, one row
per category id (M3-05); a tool of a category it does not hold is denied. An
irreversible action always needs a confirmation that comes from the interface, never
from the model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Protocol, get_args, runtime_checkable

from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.shared.events import ActionDecision, Decision, Role, ToolCall

__all__ = [
    "DEFAULT_PERMISSIONS",
    "FIXED_CATEGORIES",
    "KEYBOARD",
    "LEVELS",
    "NO_CONFIRMATION",
    "Overrides",
    "Policy",
    "Role",
]

_ALLOW, _APPROVAL, _DENY = Decision.ALLOWED, Decision.NEEDS_APPROVAL, Decision.DENIED


def _row(
    parent: Decision, adult: Decision, teen: Decision, child: Decision, guest: Decision
) -> dict[Role, Decision]:
    return {"parent": parent, "adult": adult, "teen": teen, "child": child, "guest": guest}


def _all_allowed() -> dict[Role, Decision]:
    return _row(_ALLOW, _ALLOW, _ALLOW, _ALLOW, _ALLOW)


def _guest_denied() -> dict[Role, Decision]:
    return _row(_ALLOW, _ALLOW, _ALLOW, _ALLOW, _DENY)


def _adults_only() -> dict[Role, Decision]:
    return _row(_ALLOW, _ALLOW, _DENY, _DENY, _DENY)


# Each row its own: an override changing one never changes another.

# The permission table of the technical spec (section 7), by category id (M3-05).
# Cells that are not plain allowed, approval or denied map as the ticket says, until
# their tools exist.
DEFAULT_PERMISSIONS: dict[str, dict[Role, Decision]] = {
    # Questions, web search, weather, time. A child's: allowed, with M3-09's filter.
    "info": _all_allowed(),
    "timers": _all_allowed(),  # timers, and "stop" for a ringing alarm: guests too
    "alarms": _guest_denied(),  # a family member's wake-up (M2-06): guests get timers only
    "reminders": _guest_denied(),  # personal too (M2-07)
    "lists": _guest_denied(),  # shared lists (M2-05)
    "messages": _guest_denied(),  # between members
    "memory": _guest_denied(),  # the family's memory (P-06): remember, forget
    "calendar_own": _guest_denied(),  # reading one's own calendar
    "calendar_family": _row(_ALLOW, _ALLOW, _APPROVAL, _APPROVAL, _DENY),  # writing it
    # Another member's calendar: "busy slots only" for parents and adults, denied until
    # M4 defines the tool that reads busy slots.
    "calendar_other": _row(_DENY, _DENY, _DENY, _DENY, _DENY),
    # Home automation (V2): "lights and music", "lights" for teens and children,
    # denied until V2's tools split the category.
    "home": _adults_only(),
    "email": _adults_only(),  # one's own (V2); a teen's, if a parent enables it: V2
    "purchases": _row(_APPROVAL, _APPROVAL, _DENY, _DENY, _DENY),  # money, security: on the phone
    # "Stop everything", whoever speaks (M3-07). Lifting the pause is a parent's: M3-07
    # gives it its row.
    "control": _all_allowed(),
}

# Irreversible actions of these categories need no confirmation. Forgetting a memory
# goes the privacy-protecting way, and a mistake is repaired by telling the fact again
# (technical spec, section 7; ticket P-06).
NO_CONFIRMATION = frozenset({"memory"})

# Rows no parent changes: "stop everything" is never refused (M3-07). The rings' own
# "stop" is a hidden tool, decided on the table alone.
FIXED_CATEGORIES = frozenset({"control"})

# The keyboard, a fixed principal with the parent role: the `jarvis` commands (export,
# erase, permissions) decide and are logged as it (M3-05). Never a profile's id (ULIDs).
KEYBOARD = "prf_keyboard"

# The levels a parent sets a cell to (`jarvis permission set`, M3-05).
LEVELS: Mapping[str, Decision] = {
    "allowed": Decision.ALLOWED,
    "approval": Decision.NEEDS_APPROVAL,
    "denied": Decision.DENIED,
}


@runtime_checkable
class CurrentRoles(Protocol):
    """Live roles that can be read whole, at once (`household.store.LiveRoles`): None
    while unreadable. Reading them key by key could see two states of the database."""

    def current(self) -> Mapping[str, Role] | None: ...


@dataclass(frozen=True)
class Overrides:
    """Cells a parent changed (`jarvis permission set`, M3-05), by (role, category) and
    by (profile id, category). A profile's prevails over its role's, which prevails
    over the table."""

    roles: Mapping[tuple[Role, str], Decision] = field(default_factory=dict)
    profiles: Mapping[tuple[str, str], Decision] = field(default_factory=dict)
    # The roles of the members with a cell, read with the cells (`Policy.snapshot`):
    # a member whose role cannot be read (unknown, or the roles unreadable) is absent.
    members: Mapping[str, Role] = field(default_factory=dict)


class Policy:
    """`roles`: profile id -> role, read at each decision (it may change at runtime).
    `overrides`: the cells a parent changed, read at each decision too, so that a
    change applies to the next one without a restart; None from it (the database is
    unreadable) denies every call."""

    def __init__(
        self,
        *,
        roles: Mapping[str, Role] | None = None,
        default_role: Role = "parent",
        permissions: Mapping[str, Mapping[Role, Decision]] = DEFAULT_PERMISSIONS,
        overrides: Callable[[], Overrides | None] | None = None,
    ) -> None:
        self._roles = roles if roles is not None else {}
        self._default_role = default_role
        self._permissions = permissions
        self._overrides = overrides

    def role(self, profile_id: str | None, fallback: Role | None = None) -> Role:
        """The role of a call: the profile's if there is one (an unknown id is a guest),
        else `fallback`, else the default role."""
        if profile_id is None:
            return fallback if fallback is not None else self._default_role
        if profile_id == KEYBOARD:
            return "parent"
        return self._roles.get(profile_id, "guest")

    def snapshot(self) -> Overrides | None:
        """The cells a parent changed, read once for a whole tool list (`offers`), with
        the roles of the members who have one. None: unreadable."""
        cells = self._overrides() if self._overrides is not None else Overrides()
        if cells is None or not cells.profiles:
            return cells
        roles = self._roles.current() if isinstance(self._roles, CurrentRoles) else self._roles
        if not roles:  # unreadable (or nobody): no member's own cell applies
            return cells
        ids = {profile_id for profile_id, _ in cells.profiles}
        return replace(cells, members={i: roles[i] for i in ids if i in roles})

    def decide(self, call: ToolCall, tool: ToolManifest) -> ActionDecision:
        # Jarvis's own calls (stop, export, erase: hidden tools) are decided on the table
        # alone: no cell, and no unreadable table, stops a ringing alarm or a person's
        # data rights.
        overrides = Overrides() if tool.hidden else self.snapshot()
        role = self.role(call.profile_id, call.role)
        if overrides is not None and call.profile_id is not None:
            role = overrides.members.get(call.profile_id, role)  # as its cell was read
        if overrides is None:
            decision, reason = Decision.DENIED, "permissions unreadable"
        else:
            decision, reason = self._decide(tool, role, overrides, call.profile_id)
        return ActionDecision(call_id=call.id, decision=decision, reason=reason, lang=call.lang)

    def offers(self, tool: ToolManifest) -> bool:
        """Whether the model may be offered `tool`, whoever speaks: when some role, or a
        member a parent opened its cell for, may use it. The offer is the same for every
        role (M3-04, Ben's decision; ADR 0004 amended 2026-12-16): a tool list per role
        would break the prompt cache at each change of speaker, and a guest asking for a
        denied tool must reach `decide`, which leads to "qui me parle ?". `decide` still
        judges every call, again at execution."""
        return self.offers_from(tool, self.snapshot())

    def offers_from(self, tool: ToolManifest, overrides: Overrides | None) -> bool:
        """`offers`, with the cells read once for a whole tool list (`snapshot()`)."""
        if overrides is None:
            return False
        if any(
            self._decide(tool, role, overrides)[0] is not Decision.DENIED for role in get_args(Role)
        ):
            return True
        return any(
            self._decide(tool, overrides.members[profile_id], overrides, profile_id)[0]
            is not Decision.DENIED
            for profile_id, category in overrides.profiles
            if category == tool.category and profile_id in overrides.members
        )

    def _decide(
        self,
        tool: ToolManifest,
        role: Role,
        overrides: Overrides,
        profile_id: str | None = None,
    ) -> tuple[Decision, str]:
        row = self._permissions.get(tool.category)
        if row is None:
            return Decision.DENIED, f"unknown category {tool.category!r}"
        decision = row.get(role, Decision.DENIED)
        if tool.category not in FIXED_CATEGORIES:  # a cell left from before is ignored
            decision = overrides.roles.get((role, tool.category), decision)
            if profile_id is not None and profile_id in overrides.members:  # else no cell
                decision = overrides.profiles.get((profile_id, tool.category), decision)
        if (
            decision is Decision.ALLOWED
            and tool.side_effect == "irreversible"
            and tool.category not in NO_CONFIRMATION
        ):
            return Decision.NEEDS_APPROVAL, "irreversible: the interface asks for confirmation"
        return decision, f"{tool.category} for {role}"
