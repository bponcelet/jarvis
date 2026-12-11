"""Decisions on tool calls (AGENTS rule 3; technical spec, section 7; ticket P-05).

The model only sees the tools `allows` lets through for the profile, and every call is
decided again here, then checked once more at execution: a model error or manipulation
is never enough to trigger an action.

Prototype: profiles come with milestone M3, so everyone is the default role (parent),
and the table below holds only the categories the prototype's tools use. An irreversible
action always needs a confirmation that comes from the interface, never from the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.shared.events import ActionDecision, Decision, ToolCall

Role = Literal["parent", "adult", "teen", "child", "guest"]

_ALL_ALLOWED: dict[Role, Decision] = dict.fromkeys(
    ("parent", "adult", "teen", "child", "guest"), Decision.ALLOWED
)
_GUEST_DENIED: dict[Role, Decision] = {**_ALL_ALLOWED, "guest": Decision.DENIED}

# Rows of the permission table of the technical spec (section 7) used so far.
DEFAULT_PERMISSIONS: dict[str, dict[Role, Decision]] = {
    "info": _ALL_ALLOWED,  # questions, web search, weather, time (child filtering: M3)
    "timers": _ALL_ALLOWED,  # timers, and "stop" for a ringing alarm
    "reminders": _GUEST_DENIED,  # personal too (M2-07)
    "alarms": _GUEST_DENIED,  # a family member's wake-up (M2-06): guests get timers only
    "lists": _GUEST_DENIED,  # shared lists (M2-05): guests get timers only
    "messages": _GUEST_DENIED,
    "memory": _GUEST_DENIED,  # the family's memory (P-06): remember, forget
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

    def role(self, profile_id: str | None) -> Role:
        if profile_id is None:
            return self._default_role
        return self._roles.get(profile_id, self._default_role)

    def decide(self, call: ToolCall, tool: ToolManifest) -> ActionDecision:
        decision, reason = self._decide(tool, call.profile_id)
        return ActionDecision(call_id=call.id, decision=decision, reason=reason, lang=call.lang)

    def allows(self, tool: ToolManifest, profile_id: str | None) -> bool:
        """Whether the model may be offered `tool` for this profile."""
        return self._decide(tool, profile_id)[0] is not Decision.DENIED

    def _decide(self, tool: ToolManifest, profile_id: str | None) -> tuple[Decision, str]:
        role = self.role(profile_id)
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
