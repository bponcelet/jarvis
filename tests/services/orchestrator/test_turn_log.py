"""Every turn of `jarvis talk` in `data/turns.jsonl` (ticket P-08)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from jarvis.services.orchestrator.turn_log import ToolCallRecord, TurnLog, TurnRecord

NOW = datetime(2026, 12, 7, 18, 0, tzinfo=UTC)


def record(ended_at: datetime = NOW, **fields: object) -> TurnRecord:
    values: dict[str, object] = {
        "conversation_id": "conv_1",
        "ended_at": ended_at,
        "lang": "fr",
        "question": "Mets un minuteur de 10 minutes pour les pâtes",
        "answer": "C'est parti pour 10 minutes, minuteur pâtes.",
        "tools": (
            ToolCallRecord(
                name="timer_start",
                arguments={"label": "pâtes", "seconds": 600},
                status="done",
                summary="timer pâtes started",
                data={"seconds": 600},
            ),
        ),
        "stt_ms": 180.0,
        "first_token_ms": 1200.0,
        "first_sentence_ms": 1210.0,
        "first_audio_ms": 1350.0,
    }
    values.update(fields)
    return TurnRecord.model_validate(values)


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_turn_is_one_json_line_with_every_stage(tmp_path: Path) -> None:
    path = tmp_path / "data" / "turns.jsonl"  # the folder is created
    log = TurnLog(
        path, model="mistral-small3.2:24b", voice="ff_siwis", audio_mode="voice", clock=lambda: NOW
    )
    first = log.append(record())
    log.append(record(question="Stop.", answer="", kind="stop", tools=()))

    one, two = lines(path)
    assert one["id"] == first.id and str(one["id"]).startswith("turn_")
    assert one["ended_at"] == "2026-12-07T18:00:00Z"  # end of speech, UTC
    assert (one["stt_ms"], one["first_token_ms"], one["first_sentence_ms"]) == (180, 1200, 1210)
    assert one["first_audio_ms"] == 1350 and one["interrupted"] is False
    assert one["tools"] == [
        {
            "name": "timer_start",
            "arguments": {"label": "pâtes", "seconds": 600},
            "status": "done",
            "summary": "timer pâtes started",  # what the tool answered (M1-10)
            "data": {"seconds": 600},
        }
    ]
    assert (one["model"], one["voice"], one["kind"]) == (
        "mistral-small3.2:24b",
        "ff_siwis",
        "answer",
    )
    assert one["audio_mode"] == "voice"  # how the end of speech was found (M1-06)
    assert two["kind"] == "stop" and two["id"] != one["id"]


def test_text_stays_readable(tmp_path: Path) -> None:
    path = tmp_path / "turns.jsonl"
    TurnLog(path).append(record())
    assert "pâtes" in path.read_text(encoding="utf-8")


def test_turns_older_than_the_retention_are_removed(tmp_path: Path) -> None:
    path = tmp_path / "turns.jsonl"
    log = TurnLog(path, retention_days=30, clock=lambda: NOW)
    log.append(record(NOW - timedelta(days=31), question="old"))
    log.append(record(NOW - timedelta(days=29), question="recent"))
    log.append(record(NOW, question="now"))
    path.write_text(path.read_text(encoding="utf-8") + "not json\n", encoding="utf-8")

    assert log.prune() == 2  # the old turn and the unreadable line
    assert [line["question"] for line in lines(path)] == ["recent", "now"]


def test_pruning_a_missing_log_does_nothing(tmp_path: Path) -> None:
    assert TurnLog(tmp_path / "turns.jsonl").prune() == 0
    assert not (tmp_path / "turns.jsonl").exists()
