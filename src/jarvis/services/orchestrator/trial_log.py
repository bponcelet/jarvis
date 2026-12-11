"""The trial log: failures noticed in daily use, one table row each (ticket P-08).

"Jarvis, note que ça n'a pas marché" appends the previous exchange here. The file is in
`data/` and never committed: it holds what the family said. Ben fills in the last two
columns (what was expected, and the label of the ticket to write).
"""

from __future__ import annotations

import os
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

    def of_person(self, profile_id: str) -> list[str]:
        """The person's rows, for the right to their data (M3-01)."""
        return [line for line in self._lines() if _who(line) == profile_id]

    def erase_person(self, profile_id: str) -> int:
        """Remove the person's rows; returns how many (M3-01). As the turn log's: a row
        Jarvis appends between the read and the replace would be lost."""
        lines = self._lines()
        kept = [line for line in lines if _who(line) != profile_id]
        if len(kept) < len(lines):
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(
                "".join(f"{line}\n" for line in kept), encoding="utf-8", newline="\n"
            )
            os.replace(temporary, self.path)
        return len(lines) - len(kept)

    def _lines(self) -> list[str]:
        if not self.path.exists():
            return []
        return self.path.read_text(encoding="utf-8").splitlines()


def _who(line: str) -> str | None:
    """The "Who" cell of a table row; None for any other line."""
    cells = line.split(" | ")
    return cells[1].strip() if line.startswith("| ") and len(cells) > 2 else None


def _row(turn: TurnRecord) -> str:
    details = [f"{tool.name} {tool.status}" for tool in turn.tools]
    notes = [f"tools: {', '.join(details)}"] if details else []
    if turn.first_audio_ms is not None:
        notes.append(f"first audio {turn.first_audio_ms:.0f} ms")
    notes.append(turn.id)
    happened = f"{_cell(turn.answer)} ({'; '.join(notes)})".strip()
    date = turn.ended_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")
    # The speaker's opaque id; "household" until voices are recognised (M3-04), and for
    # a guest.
    who = turn.profile_id or "household"
    return f"| {date} | {who} | {_cell(turn.question)} | {happened} |  |  |"


def _cell(text: str) -> str:
    """One table cell: on one line, with its pipes escaped."""
    return " ".join(text.split()).replace("|", "\\|")
