"""Facts the family asked Jarvis to remember (ticket P-06), kept in SQLite.

The prototype's store (ADR 0008): one table holding part of `memory_fact` (technical
spec, section 6). PostgreSQL with vectors replaces it at milestone M5 behind the same
methods. Until voices are recognised (M3), every fact belongs to the household.

Fact text is personal data: it is never logged, only fact ids are.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

Scope = Literal["person", "household"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_fact (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL CHECK (scope IN ('person', 'household')),
    profile_id TEXT,
    text TEXT NOT NULL,
    lang TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


@dataclass(frozen=True, slots=True)
class Fact:
    id: str
    text: str
    lang: str
    created_at: datetime  # UTC
    scope: Scope = "household"
    profile_id: str | None = None


class FactStore:
    """Facts in the SQLite file `path` (its folder is created); ":memory:" for tests.

    Each change is committed at once: a fact is kept as soon as it is confirmed, and a
    deleted fact never comes back, even after a crash.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        # A forgotten or erased fact is overwritten, not left in free pages (M3-01).
        self._db.execute("PRAGMA secure_delete = ON")
        self._clock = clock
        with self._db:
            self._db.execute(_SCHEMA)

    def add(
        self, text: str, lang: str, *, scope: Scope = "household", profile_id: str | None = None
    ) -> Fact:
        fact = Fact(
            id=f"fact_{uuid.uuid4().hex}",
            text=text,
            lang=lang,
            created_at=self._clock().astimezone(UTC),
            scope=scope,
            profile_id=profile_id,
        )
        with self._db:
            self._db.execute(
                "INSERT INTO memory_fact (id, scope, profile_id, text, lang, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (fact.id, scope, profile_id, text, lang, fact.created_at.isoformat()),
            )
        return fact

    def all(self) -> list[Fact]:
        """Every fact, newest first."""
        rows = self._db.execute(
            "SELECT id, scope, profile_id, text, lang, created_at FROM memory_fact "
            "ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
        return [
            Fact(
                id=fact_id,
                text=text,
                lang=lang,
                created_at=datetime.fromisoformat(created_at),
                scope=scope,
                profile_id=profile_id,
            )
            for fact_id, scope, profile_id, text, lang, created_at in rows
        ]

    def visible_to(self, profile_id: str | None) -> list[Fact]:
        """The facts a turn may use, newest first (M3-04): the household's, offered to
        everyone, guests included; and the speaker's own, offered to them only. A turn
        with no profile (a guest, or close voices) gets household facts only."""
        return [
            fact
            for fact in self.all()
            if fact.scope == "household"
            or (profile_id is not None and fact.profile_id == profile_id)
        ]

    def of_person(self, profile_id: str) -> list[Fact]:
        """The person's own facts, for the right to their data (M3-01). Household facts
        belong to no one and stay."""
        return [fact for fact in self.all() if fact.profile_id == profile_id]

    def erase_person(self, profile_id: str) -> int:
        """Delete the person's own facts for good; returns how many (M3-01)."""
        with self._db:
            cursor = self._db.execute("DELETE FROM memory_fact WHERE profile_id = ?", (profile_id,))
        return cursor.rowcount

    def delete(self, fact_id: str) -> bool:
        """Delete a fact for good; False if there was none with this id."""
        with self._db:
            cursor = self._db.execute("DELETE FROM memory_fact WHERE id = ?", (fact_id,))
        return cursor.rowcount > 0

    def close(self) -> None:
        self._db.close()
