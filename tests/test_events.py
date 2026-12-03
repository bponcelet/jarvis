from datetime import UTC, datetime

from jarvis.shared.events import Speaker, ToolResult, ToolStatus, Utterance

SPEC_EXAMPLE = {
    "id": "utt_01J9",
    "device_id": "living-1",
    "room": "living_room",
    "text": "Jarvis, à quelle heure je dois partir pour le dentiste ?",
    "lang": "fr",
    "speaker": {"profile_id": "ben", "confidence": 0.91},
    "started_at": "2026-12-02T08:41:12.300Z",
    "ended_at": "2026-12-02T08:41:15.020Z",
    "conversation_id": "conv_01J9",
}


def test_utterance_matches_spec_example() -> None:
    utt = Utterance.model_validate(SPEC_EXAMPLE)
    assert utt.speaker.profile_id == "ben"
    assert utt.started_at.tzinfo is not None
    assert Utterance.model_validate_json(utt.model_dump_json()) == utt


def test_unknown_voice_has_no_profile() -> None:
    utt = Utterance(
        device_id="laptop",
        text="bonjour",
        lang="fr",
        speaker=Speaker(profile_id=None, confidence=0.2),
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        conversation_id="conv_1",
    )
    assert utt.id.startswith("utt_")


def test_tool_result_is_untrusted_by_default() -> None:
    res = ToolResult(call_id="call_1", status=ToolStatus.DONE, summary="ok", source="weather")
    assert res.untrusted is True
    assert res.model_dump()["status"] == "done"
