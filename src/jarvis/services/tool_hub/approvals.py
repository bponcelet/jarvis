"""A parent's approval, as the registry asks for it (ticket M3-08; ADR 0021).

A call whose cell asks for a parent's approval waits in the registry, bound to that very
call, for 10 minutes. The registry asks the parents' phones through an `Approver` (the
Telegram channel), which hands each parent's answer back (`ToolRegistry.answer_approval`).
The first valid answer decides; the result goes back to the requester
(`ToolRegistry.on_approval_result`). Everything here lives in memory: a restart refuses
the approvals under way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.shared.events import ToolCall, ToolStatus

__all__ = ["Answered", "ApprovalEnd", "ApprovalRequest", "ApprovalResult", "Approver"]

# How an approval ended: a parent's answer, the time, "stop everything", or an "Allow"
# that could not be used ("failed": not recorded, or its target not read again; nothing
# ran). "changed": allowed, but what it acts on changed since that parent's message
# (PR 5b); recorded `allowed`, the action log saying nothing ran.
Ending = Literal["allowed", "denied", "expired", "stopped", "failed", "changed"]


@dataclass(frozen=True)
class ApprovalRequest:
    """What the parents are asked: `id` is opaque (the buttons carry it, nothing else);
    `call` is the call that waits. Its restatement for the parents, from the locales and
    never in the model's words, comes with the phones' messages (PR 5)."""

    id: str
    call: ToolCall


@dataclass(frozen=True)
class ApprovalEnd:
    """How an approval ended, for the parents' messages: `by` is the parent who answered
    (a profile id), None for the time or "stop everything"; `outcome`, after "Allow",
    what came of the call (AGENTS rule 8: "done" only when it is)."""

    status: Ending
    by: str | None = None
    outcome: ToolStatus | None = None


@dataclass(frozen=True)
class ApprovalResult:
    """What the requester is told: the call, how its approval ended, and its outcome
    (run, denied, or expired), said from its envelope (AGENTS rule 8)."""

    approval_id: str
    call: ToolCall
    outcome: ToolOutcome
    status: Ending


@dataclass(frozen=True)
class Answered:
    """A parent's answer as the registry took it: `accepted` when it decided, else why
    not (`reason`, for the log and the parent's reply): unknown or ended, not a parent."""

    accepted: bool
    reason: str


class Approver(Protocol):
    """The parents' phones (the Telegram channel, ADR 0021)."""

    def reachable(self) -> bool:
        """Whether some parent can be asked now (a linked parent's account)."""

    async def ask(self, request: ApprovalRequest) -> None:
        """Send the request to every linked parent, with "Allow" and "Deny"."""

    async def closed(self, approval_id: str, end: ApprovalEnd) -> None:
        """The approval ended: the parents' messages say how, and who answered."""
