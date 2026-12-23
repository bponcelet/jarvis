"""Messages exchanged between services (technical spec, section 4).

Every event carries a `type` (to dispatch it from a mixed stream), an `id`
with a per-type prefix, a `lang` (ISO 639-1) and a `created_at` timestamp.
All timestamps are timezone-aware and normalised to UTC; naive ones are rejected.

Field names are part of the contract: change them only with a migration plan,
then regenerate the JSON Schemas (`uv run python -m jarvis.shared.schemas`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[
    AwareDatetime,
    AfterValidator(_to_utc),
    Field(description="ISO 8601, timezone-aware, normalised to UTC"),
]
"""A timezone-aware datetime, converted to UTC. Serialised as ISO 8601 with `Z`."""

Lang = Annotated[str, Field(pattern=r"^[a-z]{2}$", description="ISO 639-1 language code")]


def _now() -> datetime:
    return datetime.now(UTC)


def _event_id(prefix: str) -> Any:
    """An id field `<prefix>_<alphanumeric>`, generated when not given."""
    return Field(
        default_factory=lambda: f"{prefix}_{uuid4().hex}",
        pattern=rf"^{prefix}_[0-9A-Za-z]+$",
    )


class _Frozen(BaseModel):
    # The serialisation schema describes messages as they travel: defaults included.
    model_config = ConfigDict(
        frozen=True, extra="forbid", json_schema_serialization_defaults_required=True
    )


class Event(_Frozen):
    """Base of every event. Subclasses add `type` and `id`."""

    lang: Lang
    created_at: UtcDatetime = Field(default_factory=_now)


Role = Literal["parent", "adult", "teen", "child", "guest"]


class Speaker(_Frozen):
    """Who spoke an utterance, as identified by voice (M3-04). Part of `Utterance`.

    A turn decided by role only (a guest; the less privileged of two close voices)
    carries a role and no `profile_id`, so no one's facts, history or ownership are used.
    """

    profile_id: str | None = Field(description="None when no single member is recognised")
    role: Role = Field(description="the turn's role: the member's, or the role-only one")
    confidence: float = Field(
        ge=0.0, le=1.0, description="the best profile's cosine score, clamped to [0, 1]"
    )


class Utterance(Event):
    """A transcribed request from a family member (voice hub, or a channel)."""

    type: Literal["utterance"] = "utterance"
    id: str = _event_id("utt")
    device_id: str
    room: str | None = None
    text: str
    speaker: Speaker
    started_at: UtcDatetime
    ended_at: UtcDatetime
    conversation_id: str

    @model_validator(mode="after")
    def _ends_after_start(self) -> Utterance:
        if self.ended_at < self.started_at:
            raise ValueError("ended_at is before started_at")
        return self


class AssistantReply(Event):
    """Jarvis's complete answer to an utterance."""

    type: Literal["assistant_reply"] = "assistant_reply"
    id: str = _event_id("rep")
    conversation_id: str
    in_reply_to: str
    text: str


class ToolCall(Event):
    """A tool call submitted to `policy` (AGENTS rule 3), built from the model's request."""

    type: Literal["tool_call"] = "tool_call"
    id: str = _event_id("call")
    conversation_id: str
    profile_id: str | None
    # Used by `policy` only when `profile_id` is None (M3-04): a member's role is always
    # read fresh from their profile. Set by the orchestrator, never by the model.
    role: Role | None = None
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolStatus(StrEnum):
    DONE = "done"
    UNVERIFIED = "unverified"
    FAILED = "failed"


class ToolResult(Event):
    """Normalised tool response (technical spec, section 10).

    Jarvis only announces success when `status` is `done` (AGENTS rule 8).
    """

    type: Literal["tool_result"] = "tool_result"
    id: str = _event_id("res")
    call_id: str
    status: ToolStatus
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    source: str
    untrusted: bool = True


class Decision(StrEnum):
    ALLOWED = "allowed"
    # The interface's yes or no, before an irreversible action (M3-06).
    NEEDS_CONFIRMATION = "needs_confirmation"
    # A parent's yes, on their phone (M3-08).
    NEEDS_APPROVAL = "needs_approval"
    DENIED = "denied"


class ActionDecision(Event):
    """`policy`'s decision on a tool call; approvals refer to its `id`."""

    type: Literal["action_decision"] = "action_decision"
    id: str = _event_id("dec")
    call_id: str
    decision: Decision
    reason: str
    approver_profile_id: str | None = None
    # The grants (a yes, an approval) an `allowed` decision rests on: used up, once, when
    # the call runs (M3-06).
    grant_ids: list[str] = Field(default_factory=list)


class Priority(StrEnum):
    INFO = "info"
    USEFUL = "useful"
    URGENT = "urgent"


class ProactiveCandidate(Event):
    """A message a scheduler rule proposes; the usefulness filter decides (spec, section 9)."""

    type: Literal["proactive_candidate"] = "proactive_candidate"
    id: str = _event_id("pro")
    rule: str
    recipient_profile_id: str | None
    priority: Priority
    content: dict[str, Any]
    expires_at: UtcDatetime
    channel: Literal["voice", "telegram", "both"] = "both"


AnyEvent = Annotated[
    Utterance | AssistantReply | ToolCall | ToolResult | ActionDecision | ProactiveCandidate,
    Field(discriminator="type"),
]
"""Any event, dispatched on its `type` field."""

_any_event: TypeAdapter[AnyEvent] = TypeAdapter(AnyEvent)


def parse_event(data: str | bytes) -> AnyEvent:
    """Parse one event from JSON, whatever its type. Raises `pydantic.ValidationError`."""
    return _any_event.validate_json(data)
