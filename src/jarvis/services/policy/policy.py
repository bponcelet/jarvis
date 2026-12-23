"""Decisions on tool calls (AGENTS rule 3; technical spec, section 7; ticket P-05).

The model is offered the tools `offers` lets through, the same whoever speaks (M3-04),
and every call is decided here for the speaker's role, then checked once more at
execution: a model error or manipulation is never enough to trigger an action.

The role of a call: a member's comes fresh from their profile (`roles`, which may change
at runtime), at decision and again at execution. A call with no profile uses the role
the orchestrator set (`ToolCall.role`: a guest, or the less privileged of two close
voices, M3-04), else the default role: the keyboard's, a parent. An id that is not a
known profile (erased, or never one) is a guest. The table below is the spec's, one row
per category id (M3-05); a tool of a category it does not hold is denied. An
irreversible action always needs a confirmation that comes from the interface, never
from the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import get_args

from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.shared.events import ActionDecision, Decision, Role, ToolCall

__all__ = ["DEFAULT_PERMISSIONS", "NO_CONFIRMATION", "Policy", "Role"]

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


class Policy:
    """`roles`: profile id -> role, read at each decision (it may change at runtime)."""

    def __init__(
        self,
        *,
        roles: Mapping[str, Role] | None = None,
        default_role: Role = "parent",
        permissions: Mapping[str, Mapping[Role, Decision]] = DEFAULT_PERMISSIONS,
    ) -> None:
        self._roles = roles if roles is not None else {}
        self._default_role = default_role
        self._permissions = permissions

    def role(self, profile_id: str | None, fallback: Role | None = None) -> Role:
        """The role of a call: the profile's if there is one (an unknown id is a guest),
        else `fallback`, else the default role."""
        if profile_id is None:
            return fallback if fallback is not None else self._default_role
        return self._roles.get(profile_id, "guest")

    def decide(self, call: ToolCall, tool: ToolManifest) -> ActionDecision:
        decision, reason = self._decide(tool, self.role(call.profile_id, call.role))
        return ActionDecision(call_id=call.id, decision=decision, reason=reason, lang=call.lang)

    def offers(self, tool: ToolManifest) -> bool:
        """Whether the model may be offered `tool`, whoever speaks: when some role may use
        it. The offer is the same for every role (M3-04, Ben's decision; ADR 0004 amended
        2026-12-16): a tool list per role would break the prompt cache at each change of
        speaker, and a guest asking for a denied tool must reach `decide`, which leads to
        "qui me parle ?". `decide` still judges every call, again at execution."""
        return any(self._decide(tool, role)[0] is not Decision.DENIED for role in get_args(Role))

    def _decide(self, tool: ToolManifest, role: Role) -> tuple[Decision, str]:
        row = self._permissions.get(tool.category)
        if row is None:
            return Decision.DENIED, f"unknown category {tool.category!r}"
        decision = row.get(role, Decision.DENIED)
        if (
            decision is Decision.ALLOWED
            and tool.side_effect == "irreversible"
            and tool.category not in NO_CONFIRMATION
        ):
            return Decision.NEEDS_APPROVAL, "irreversible: the interface asks for confirmation"
        return decision, f"{tool.category} for {role}"
