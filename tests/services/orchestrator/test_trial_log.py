""" "Jarvis, note que ça n'a pas marché" copies the last exchange to the trial log (P-08)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from jarvis.services.orchestrator.trial_log import HEADER, TrialLog
from jarvis.services.orchestrator.turn_log import ToolCallRecord, TurnRecord

TURN = TurnRecord(
    id="turn_abc",
    conversation_id="conv_1",
    ended_at=datetime(2026, 12, 7, 18, 5, 30, tzinfo=UTC),
    lang="fr",
    question="Quel temps | fera-t-il\ndemain ?",
    answer="Je regarde.\nDemain, il pleuvra.",
    tools=(ToolCallRecord(name="weather_forecast", arguments={"day": 1}, status="done"),),
    first_audio_ms=1243.4,
)


def test_the_first_entry_creates_the_table(tmp_path: Path) -> None:
    path = tmp_path / "data" / "trial-log.md"
    TrialLog(path).add(TURN)
    text = path.read_text(encoding="utf-8")
    assert text.startswith(HEADER)
    row = text.splitlines()[-1]
    assert row == (
        "| 2026-12-07T18:05Z | household | Quel temps \\| fera-t-il demain ? "
        "| Je regarde. Demain, il pleuvra. (tools: weather_forecast done; "
        "first audio 1243 ms; turn_abc) |  |  |"
    )


def test_entries_are_appended_below(tmp_path: Path) -> None:
    path = tmp_path / "trial-log.md"
    path.write_text(HEADER + "| written by hand | | | | | |", encoding="utf-8")  # no final newline
    log = TrialLog(path)
    log.add(TURN)
    log.add(TURN.model_copy(update={"id": "turn_def", "tools": (), "first_audio_ms": None}))
    rows = path.read_text(encoding="utf-8").splitlines()
    assert rows[-3] == "| written by hand | | | | | |"
    assert "turn_abc" in rows[-2]
    assert rows[-1].endswith("Je regarde. Demain, il pleuvra. (turn_def) |  |  |")
