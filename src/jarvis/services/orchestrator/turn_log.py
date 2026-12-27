"""Every turn of `jarvis talk`, one JSON line each, in `data/turns.jsonl` (ticket P-08).

This is conversation data, not a technical log: it holds what was said, so it stays in
`data/` (never committed, never sent out) and turns older than `retention_days` (30,
technical spec, section 12) are removed at startup. Durations are in milliseconds from
the end of speech (the key release with push-to-talk), stored as a UTC time.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

log = logging.getLogger(__name__)


def _turn_id() -> str:
    return f"turn_{uuid.uuid4().hex[:12]}"


def utc_now() -> datetime:
    return datetime.now(UTC)


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str
    # What the tool answered, so that an answer can be checked against it (M1-10).
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class TurnRecord(BaseModel):
    """One turn: what was heard and said, the tool calls, and the time each stage took."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=_turn_id)
    conversation_id: str
    ended_at: AwareDatetime  # end of speech
    # Who spoke: an opaque id, never a name; None for a guest, close voices, or before
    # anyone enrols (M3-04). Export and erasure go by it (M3-01).
    profile_id: str | None = None
    lang: str
    # unsure: Whisper was too unsure, Jarvis asked again (M1-14). confirm: an answer to
    # "je confirme ?", and the call it ran (M3-06). halt: "arrête tout"; resume:
    # "reprends", and its call (M3-07).
    kind: Literal["answer", "stop", "trial", "unsure", "who", "confirm", "halt", "resume"] = (
        "answer"
    )
    question: str
    answer: str = ""
    tools: tuple[ToolCallRecord, ...] = ()
    # The tool the fast path called without the model ("timer.start", "memory.forget").
    fast_intent: str | None = None
    stt_ms: float | None = None
    stt_confidence: float | None = None  # Whisper's, to tune stt.min_confidence
    first_token_ms: float | None = None
    first_sentence_ms: float | None = None
    first_audio_ms: float | None = None
    interrupted: bool = False
    # The voice's score against the best profile, clamped to [0, 1]; None when it was
    # not compared with profiles: too short, nobody enrolled, a failure (M3-04). Never
    # a name.
    speaker_confidence: float | None = None
    speaker_wait_ms: float | None = None  # how long the turn waited for the speaker
    # What produced the answer, to compare configurations (improvement loop).
    model: str | None = None
    voice: str | None = None
    # How the end of speech was found: key release or detected silence (M1-06).
    audio_mode: Literal["push_to_talk", "voice"] | None = None


class TurnLog:
    def __init__(
        self,
        path: Path | str,
        *,
        model: str | None = None,
        voice: str | None = None,
        audio_mode: Literal["push_to_talk", "voice"] | None = None,
        retention_days: int = 30,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.path = Path(path)
        self._model = model
        self._voice = voice
        self._audio_mode = audio_mode
        self._retention = timedelta(days=retention_days)
        self._clock = clock

    def append(self, record: TurnRecord) -> TurnRecord:
        """Write the turn, stamped with the model, voice and audio mode; returns it."""
        stamps = {"model": self._model, "voice": self._voice, "audio_mode": self._audio_mode}
        record = record.model_copy(update=stamps)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(record.model_dump_json() + "\n")
        return record

    def prune(self) -> int:
        """Remove turns older than the retention, and unreadable lines; returns how many."""
        if not self.path.exists():
            return 0
        oldest = self._clock() - self._retention
        kept, removed = [], 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                ended_at = TurnRecord.model_validate_json(line).ended_at
            except ValidationError:
                removed += 1
                continue
            if ended_at < oldest:
                removed += 1
            else:
                kept.append(line)
        if removed:
            self._write(kept)
            log.info("turn log: %d turns removed", removed)
        return removed

    def of_person(self, profile_id: str) -> list[TurnRecord]:
        """The person's turns, for the right to their data (M3-01)."""
        return [turn for turn in self._read() if turn.profile_id == profile_id]

    def erase_person(self, profile_id: str) -> int:
        """Remove the person's turns; returns how many (M3-01). A turn Jarvis appends
        between the read and the replace would be lost: `jarvis profile erase` is run when
        the person is not talking, and a rerun finds nothing left to remove."""
        if not self.path.exists():
            return 0
        kept, removed = [], 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                mine = TurnRecord.model_validate_json(line).profile_id == profile_id
            except ValidationError:
                mine = False  # prune removes unreadable lines
            if mine:
                removed += 1
            else:
                kept.append(line)
        if removed:
            self._write(kept)
        return removed

    def _read(self) -> list[TurnRecord]:
        if not self.path.exists():
            return []
        turns = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                turns.append(TurnRecord.model_validate_json(line))
            except ValidationError:
                continue
        return turns

    def _write(self, lines: list[str]) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")
        os.replace(temporary, self.path)

    def __len__(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open(encoding="utf-8") as file:
            return sum(1 for line in file if line.strip())
