"""Messages exchanged between services (technical spec, section 4).

Every event carries an id, a language and UTC timestamps. Field names are part
of the contract: change them only with a migration plan.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _now() -> datetime:
    return datetime.now(UTC)


class Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Speaker(Event):
    profile_id: str | None = Field(description="None when the voice is unknown")
    confidence: float = Field(ge=0.0, le=1.0)


class Utterance(Event):
    id: str = Field(default_factory=lambda: _id("utt"))
    device_id: str
    room: str | None = None
    text: str
    lang: str
    speaker: Speaker
    started_at: datetime
    ended_at: datetime
    conversation_id: str


class AssistantReply(Event):
    id: str = Field(default_factory=lambda: _id("rep"))
    conversation_id: str
    in_reply_to: str
    text: str
    lang: str
    created_at: datetime = Field(default_factory=_now)


class ToolCall(Event):
    id: str = Field(default_factory=lambda: _id("call"))
    conversation_id: str
    profile_id: str | None
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolStatus(StrEnum):
    DONE = "done"
    UNVERIFIED = "unverified"
    FAILED = "failed"


class ToolResult(Event):
    """Normalised tool response (technical spec, section 10)."""

    call_id: str
    status: ToolStatus
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    source: str
    untrusted: bool = True


class Decision(StrEnum):
    ALLOWED = "allowed"
    NEEDS_APPROVAL = "needs_approval"
    DENIED = "denied"


class ActionDecision(Event):
    call_id: str
    decision: Decision
    reason: str
    approver_profile_id: str | None = None
    decided_at: datetime = Field(default_factory=_now)


class Priority(StrEnum):
    INFO = "info"
    USEFUL = "useful"
    URGENT = "urgent"


class ProactiveCandidate(Event):
    id: str = Field(default_factory=lambda: _id("pro"))
    rule: str
    recipient_profile_id: str | None
    priority: Priority
    content: dict[str, Any]
    lang: str
    expires_at: datetime
    channel: Literal["voice", "telegram", "both"] = "both"
