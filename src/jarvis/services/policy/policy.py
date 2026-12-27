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

import hashlib
import json
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, get_args, runtime_checkable

from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.shared.events import ActionDecision, Decision, Role, ToolCall

__all__ = [
    "DEFAULT_PERMISSIONS",
    "FIXED_CATEGORIES",
    "GRANT_TTL_S",
    "KEYBOARD",
    "LEVELS",
    "NO_CONFIRMATION",
    "Grant",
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
    "control": _all_allowed(),  # "stop everything", whoever speaks (M3-07)
    "resume": _row(_ALLOW, _DENY, _DENY, _DENY, _DENY),  # lifting its pause: a parent's
}

# Irreversible actions of these categories need no confirmation. Forgetting a memory
# goes the privacy-protecting way, and a mistake is repaired by telling the fact again
# (technical spec, section 7; ticket P-06).
NO_CONFIRMATION = frozenset({"memory"})

# Rows no parent changes: "stop everything" is never refused, and lifting its pause stays
# a parent's (M3-07). The rings' own "stop" is a hidden tool, decided on the table alone.
FIXED_CATEGORIES = frozenset({"control", "resume"})

# A yes, or a parent's approval, holds this long for the call it was given for (M3-06).
GRANT_TTL_S = 60.0


class GrantRefused(ValueError):
    """A yes or an approval for a call made before "stop everything" (M3-07)."""


Step = Literal["confirmation", "approval"]


@dataclass(frozen=True)
class Grant:
    """A yes (`confirmation`, from the interface) or an approval (a parent's phone,
    M3-08), bound to one call: its id, its tool, its full arguments (hashed) and its
    person. Kept in memory only, used once."""

    id: str
    call_id: str
    tool: str
    arguments: str  # sha256 of the canonical JSON of every argument
    profile_id: str | None
    expires_at: float  # the policy's clock (monotonic)
    step: Step
    given_by: str | None = None  # who said yes or approved (a profile id), for the log

    def holds_for(self, call: ToolCall, step: Step, now: float) -> bool:
        return (
            self.step == step
            and self.call_id == call.id
            and self.tool == call.tool
            and self.arguments == _digest(call.arguments)
            and self.profile_id == call.profile_id
            and now < self.expires_at
        )


def _digest(arguments: Mapping[str, Any]) -> str:
    # ASCII: a lone surrogate the model wrote still hashes (it has no UTF-8 encoding).
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
        clock: Callable[[], float] = time.monotonic,
        grant_ttl_s: float = GRANT_TTL_S,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._roles = roles if roles is not None else {}
        self._clock = clock
        self._wall_clock = wall_clock  # compared with calls' `created_at` (UTC)
        self._halted_at: datetime | None = None
        # Told by `policy` itself, whatever the clock: the calls waiting for a grant since
        # the last halt, and those a halt stopped (each list bounded, oldest out).
        self._waiting: dict[str, None] = {}
        self._stopped: dict[str, None] = {}
        self._grant_ttl_s = grant_ttl_s
        self._grants: dict[str, Grant] = {}
        self._granting = threading.Lock()  # `use` is check-and-remove, at once
        self._default_role = default_role
        self._permissions = permissions
        self._overrides = overrides

    @property
    def grant_ttl_s(self) -> float:
        """How long a yes (or an approval) lasts, unless given another lifetime."""
        return self._grant_ttl_s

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
        if decision is Decision.DENIED:
            return ActionDecision(call_id=call.id, decision=decision, reason=reason, lang=call.lang)
        # The steps the call needs, the yes first (M3-06): each one a grant for this call.
        steps: list[Step] = []
        if tool.side_effect == "irreversible" and tool.category not in NO_CONFIRMATION:
            steps.append("confirmation")
        if decision is Decision.NEEDS_APPROVAL:
            steps.append("approval")
        grant_ids = []
        for step in steps:
            grant = self._held(call, step, waiting=True)
            if grant is None:
                waiting = (
                    Decision.NEEDS_CONFIRMATION
                    if step == "confirmation"
                    else Decision.NEEDS_APPROVAL
                )
                why = "irreversible: the interface asks for confirmation"
                return ActionDecision(
                    call_id=call.id,
                    decision=waiting,
                    reason=why if step == "confirmation" else reason,
                    lang=call.lang,
                )
            grant_ids.append(grant.id)
        return ActionDecision(
            call_id=call.id,
            decision=Decision.ALLOWED,
            reason=f"{reason}, {' and '.join(steps)} given" if steps else reason,
            lang=call.lang,
            grant_ids=grant_ids,
        )

    def grant(
        self,
        call: ToolCall,
        step: Step,
        *,
        ttl_s: float | None = None,
        given_by: str | None = None,
    ) -> Grant:
        """A yes for `call` (the interface heard it from the right person), or a parent's
        approval: `decide` allows that very call, with those arguments, until `ttl_s`
        (the policy's `grant_ttl_s` by default). A yes that waits for a parent's
        approval must last as long as that wait (M3-08 grants it so). `GrantRefused`
        for a call made before "stop everything": it stays denied (M3-07)."""
        now = self._clock()
        ttl_s = self._grant_ttl_s if ttl_s is None else ttl_s
        grant = Grant(
            id=f"gnt_{uuid.uuid4().hex[:16]}",
            call_id=call.id,
            tool=call.tool,
            arguments=_digest(call.arguments),
            profile_id=call.profile_id,
            expires_at=now + ttl_s,
            step=step,
            given_by=given_by,
        )
        with self._granting:  # checked with the halt's lock: no grant slips past it
            stopped = call.id in self._stopped
            if stopped or (self._halted_at is not None and call.created_at <= self._halted_at):
                raise GrantRefused("the call was made before stop everything")
            self._grants = {k: g for k, g in self._grants.items() if now < g.expires_at}
            self._grants[grant.id] = grant
        return grant

    def renew(self, call: ToolCall, step: Step, *, ttl_s: float) -> bool:
        """Make `call`'s grant for `step` last `ttl_s` from now: a yes that waits for a
        parent's approval lasts as long as that wait (M3-08). False when there is none
        (expired, used, or revoked by "stop everything")."""
        now = self._clock()
        with self._granting:
            grant = next((g for g in self._grants.values() if g.holds_for(call, step, now)), None)
            if grant is None:
                return False
            self._grants[grant.id] = replace(grant, expires_at=now + ttl_s)
        return True

    def halt(self) -> int:
        """ "Stop everything" (M3-07): every pending confirmation and approval becomes
        denied. Grants are revoked, and none is given any more for a call made before
        now. Returns how many were revoked."""
        with self._granting:
            revoked = len(self._grants)
            self._grants = {}
            self._halted_at = self._wall_clock()
            for call_id in self._waiting:
                _bounded_add(self._stopped, call_id)
            self._waiting = {}
        return revoked

    def usable(self, grant_ids: Collection[str]) -> bool:
        """Whether `use` would succeed now, without using anything."""
        now = self._clock()
        with self._granting:
            return bool(grant_ids) and all(
                (grant := self._grants.get(grant_id)) is not None and now < grant.expires_at
                for grant_id in grant_ids
            )

    def use(self, grant_ids: Collection[str]) -> bool:
        """Use the grants up as the call runs: True once, if each is still there and not
        expired; then never again."""
        now = self._clock()
        wanted = set(grant_ids)
        if not wanted:
            return False  # nothing to use: never a yes by default
        with self._granting:
            found = [self._grants.get(grant_id) for grant_id in wanted]
            if any(grant is None or now >= grant.expires_at for grant in found):
                return False
            for grant_id in wanted:
                del self._grants[grant_id]
        return True

    def _held(self, call: ToolCall, step: Step, *, waiting: bool = False) -> Grant | None:
        """The grant for `call`'s `step`, if any; else, with `waiting`, the call is noted as
        waiting for one, under the same lock, so that no halt slips in between."""
        now = self._clock()
        with self._granting:
            grant = next((g for g in self._grants.values() if g.holds_for(call, step, now)), None)
            if grant is None and waiting:
                _bounded_add(self._waiting, call.id)
            return grant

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
        return decision, f"{tool.category} for {role}"


# How many call ids `policy` keeps in each of its lists of calls waiting or stopped.
MAX_TRACKED_CALLS = 512


def _bounded_add(ids: dict[str, None], call_id: str) -> None:
    """Add `call_id` last (an insertion-ordered set), dropping the oldest past the bound."""
    ids.pop(call_id, None)
    ids[call_id] = None
    while len(ids) > MAX_TRACKED_CALLS:
        del ids[next(iter(ids))]
