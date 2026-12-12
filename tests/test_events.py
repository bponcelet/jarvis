"""Event contracts between services (technical spec, section 4; ticket M0-03)."""

from datetime import UTC, datetime, timedelta, timezone
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from jarvis.shared.events import (
    ActionDecision,
    AnyEvent,
    AssistantReply,
    Decision,
    Event,
    Priority,
    ProactiveCandidate,
    Speaker,
    ToolCall,
    ToolResult,
    ToolStatus,
    Utterance,
    parse_event,
)

SPEC_EXAMPLE = {
    "type": "utterance",
    "id": "utt_01J9",
    "device_id": "living-1",
    "room": "living_room",
    "text": "Jarvis, à quelle heure je dois partir pour le dentiste ?",
    "lang": "fr",
    "speaker": {"profile_id": "ben", "role": "parent", "confidence": 0.91},
    "started_at": "2026-12-02T08:41:12.300Z",
    "ended_at": "2026-12-02T08:41:15.020Z",
    "conversation_id": "conv_01J9",
    "created_at": "2026-12-02T08:41:15.310Z",
}

T0 = datetime(2026, 12, 2, 8, 41, 12, tzinfo=UTC)

EXAMPLES: dict[type[Event], dict[str, Any]] = {
    Utterance: SPEC_EXAMPLE,
    AssistantReply: {
        "conversation_id": "conv_01J9",
        "in_reply_to": "utt_01J9",
        "text": "Pars à 9 h 10, il y a des bouchons.",
        "lang": "fr",
    },
    ToolCall: {
        "conversation_id": "conv_01J9",
        "profile_id": "ben",
        "tool": "routing.travel_time",
        "arguments": {"destination": "dentiste", "arrive_by": "09:30"},
        "lang": "fr",
    },
    ToolResult: {
        "call_id": "call_7",
        "status": "done",
        "summary": "20 minutes de trajet",
        "data": {"minutes": 20},
        "source": "routing",
        "lang": "fr",
    },
    ActionDecision: {
        "call_id": "call_7",
        "decision": "needs_approval",
        "reason": "Un parent doit valider.",
        "lang": "fr",
    },
    ProactiveCandidate: {
        "rule": "leave_on_time",
        "recipient_profile_id": "ben",
        "priority": "useful",
        "content": {"event": "dentiste", "leave_at": "09:10"},
        "lang": "fr",
        "expires_at": "2026-12-02T09:30:00Z",
        "channel": "voice",
    },
}

ID_PREFIXES = {
    Utterance: "utt_",
    AssistantReply: "rep_",
    ToolCall: "call_",
    ToolResult: "res_",
    ActionDecision: "dec_",
    ProactiveCandidate: "pro_",
}


# --- Contract coverage ----------------------------------------------------------------


def test_every_event_is_covered() -> None:
    """A new event must join `AnyEvent`, the examples and the id prefixes."""
    union_members = set(get_args(get_args(AnyEvent)[0]))
    assert set(Event.__subclasses__()) == union_members == EXAMPLES.keys() == ID_PREFIXES.keys()


@pytest.mark.parametrize("event_class", list(EXAMPLES))
def test_every_event_carries_type_id_lang_and_timestamp(event_class: type[Event]) -> None:
    assert {"type", "id", "lang", "created_at"} <= event_class.model_fields.keys()

    event = event_class.model_validate(EXAMPLES[event_class])
    assert event.id.startswith(ID_PREFIXES[event_class])
    assert event.created_at.tzinfo == UTC


def test_event_types_are_unique() -> None:
    types = [cls.model_fields["type"].default for cls in EXAMPLES]
    assert len(set(types)) == len(types)


# --- JSON round trip ------------------------------------------------------------------


@pytest.mark.parametrize("event_class", list(EXAMPLES))
def test_json_round_trip(event_class: type[Event]) -> None:
    event = event_class.model_validate(EXAMPLES[event_class])
    wire = event.model_dump_json()

    assert event_class.model_validate_json(wire) == event
    assert parse_event(wire) == event  # dispatched on `type`


def test_utterance_matches_spec_example() -> None:
    utt = Utterance.model_validate(SPEC_EXAMPLE)

    assert utt.type == "utterance"
    assert utt.speaker.profile_id == "ben"
    assert utt.started_at == T0 + timedelta(milliseconds=300)
    assert '"started_at":"2026-12-02T08:41:12.300000Z"' in utt.model_dump_json()


def test_parse_event_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        parse_event('{"type": "teleport", "lang": "fr"}')


# --- Validation -----------------------------------------------------------------------


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Utterance.model_validate({**SPEC_EXAMPLE, "started_at": "2026-12-02T08:41:12"})


def test_offset_timestamp_is_converted_to_utc() -> None:
    brussels = timezone(timedelta(hours=1))
    utt = Utterance.model_validate(
        {
            **SPEC_EXAMPLE,
            "started_at": datetime(2026, 12, 2, 9, 41, 12, tzinfo=brussels),
            "ended_at": datetime(2026, 12, 2, 9, 41, 15, tzinfo=brussels),
        }
    )
    assert utt.started_at == T0
    assert utt.started_at.tzinfo == UTC


def test_utterance_cannot_end_before_it_starts() -> None:
    with pytest.raises(ValidationError):
        Utterance.model_validate({**SPEC_EXAMPLE, "ended_at": "2026-12-02T08:41:10Z"})


@pytest.mark.parametrize("lang", ["French", "FR", "fr-BE", "f", ""])
def test_lang_is_a_two_letter_code(lang: str) -> None:
    with pytest.raises(ValidationError):
        AssistantReply.model_validate({**EXAMPLES[AssistantReply], "lang": lang})


def test_id_must_carry_the_event_prefix() -> None:
    with pytest.raises(ValidationError):
        Utterance.model_validate({**SPEC_EXAMPLE, "id": "rep_01J9"})


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Utterance.model_validate({**SPEC_EXAMPLE, "volume": 11})


def test_events_are_immutable() -> None:
    reply = AssistantReply.model_validate(EXAMPLES[AssistantReply])
    with pytest.raises(ValidationError):
        reply.text = "autre chose"  # type: ignore[misc]


# --- Semantics kept from the starter package ------------------------------------------


def test_unknown_voice_has_no_profile() -> None:
    utt = Utterance(
        device_id="laptop",
        text="bonjour",
        lang="fr",
        speaker=Speaker(profile_id=None, role="guest", confidence=0.2),
        started_at=T0,
        ended_at=T0,
        conversation_id="conv_1",
    )
    assert utt.id.startswith("utt_")


def test_tool_result_is_untrusted_by_default() -> None:
    res = ToolResult(
        call_id="call_1", status=ToolStatus.DONE, summary="ok", source="weather", lang="fr"
    )
    assert res.untrusted is True
    assert res.model_dump()["status"] == "done"


def test_enums_serialise_as_plain_strings() -> None:
    decision = ActionDecision(call_id="call_1", decision=Decision.DENIED, reason="non", lang="fr")
    candidate = ProactiveCandidate.model_validate(EXAMPLES[ProactiveCandidate])

    assert '"decision":"denied"' in decision.model_dump_json()
    assert candidate.priority is Priority.USEFUL
