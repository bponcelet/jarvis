"""The trial log: failures noticed in daily use, one table row each (ticket P-08).

"Jarvis, note que ça n'a pas marché" appends the previous exchange here. The file is in
`data/` and never committed: it holds what the family said. Ben fills in the last two
columns (what was expected, and the label of the ticket to write).
"""

from __future__ import annotations

from datetime import UTC
from pathlib import Path

from jarvis.services.orchestrator.turn_log import TurnRecord

HEADER = (
    "# Trial log\n\n"
    "Failures noticed during daily use. Each entry becomes a ticket "
    "(labels: understanding, tool, latency, voice, personality).\n"
    '"Jarvis, note que ça n\'a pas marché" appends the last exchange here; its turn id '
    "points to the full turn in `turns.jsonl`.\n\n"
    "| Date | Who | What was said | What happened | Expected | Label |\n"
    "| --- | --- | --- | --- | --- | --- |\n"
)


class TrialLog:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def add(self, turn: TurnRecord) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(HEADER, encoding="utf-8", newline="\n")
        text = self.path.read_text(encoding="utf-8")
        start = "" if text.endswith("\n") else "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(start + _row(turn) + "\n")


def _row(turn: TurnRecord) -> str:
    details = [f"{tool.name} {tool.status}" for tool in turn.tools]
    notes = [f"tools: {', '.join(details)}"] if details else []
    if turn.first_audio_ms is not None:
        notes.append(f"first audio {turn.first_audio_ms:.0f} ms")
    notes.append(turn.id)
    happened = f"{_cell(turn.answer)} ({'; '.join(notes)})".strip()
    date = turn.ended_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")
    # Until voices are recognised (M3), every exchange belongs to the household.
    return f"| {date} | household | {_cell(turn.question)} | {happened} |  |  |"


def _cell(text: str) -> str:
    """One table cell: on one line, with its pipes escaped."""
    return " ".join(text.split()).replace("|", "\\|")
