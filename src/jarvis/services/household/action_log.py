"""The action log: every decision of `policy` and every tool call (ticket M3-05).

It lives in the household database (`action_log` table), is kept a year
(`database.action_log_days`), and is part of a profile's export and erase. A line holds
ids, the tool, its arguments (long text cut, a fact's text never: see
`tool_hub.audit`), the decision, the status and a summary of the result. An execution is
written `running` before the tool runs, then given its status: one still `running` at
the next start was interrupted, and is marked so, never replayed.

The JSON logs hold ids only: a line that cannot be written is a warning without its
content.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Connection, Engine, delete, func, or_, select, update
from sqlalchemy.exc import SQLAlchemyError
from ulid import ULID

from jarvis.services.household import schema
from jarvis.services.policy.policy import KEYBOARD
from jarvis.services.tool_hub.audit import (
    DECIDED,
    INTERRUPTED,
    RUNNING,
    ActionLogError,
    cut,
    cut_all,
)

log = logging.getLogger(__name__)

# Beyond it, a line waits no longer for another process's write lock (a `jarvis`
# command): the event loop is not held, and the call is not run (review of M3-05).
LOCK_WAIT_MS = 500
GUEST = "guest"  # `lines(profile_id=GUEST)`: the calls of a voice no profile matched
DEFAULT_WAIT_MS = 5000  # pysqlite's own, restored on the pooled connection


@dataclass(frozen=True)
class ActionLine:
    id: str
    at: str  # UTC, ISO 8601
    profile_id: str | None
    tool: str
    arguments: dict[str, Any]
    decision: str
    status: str
    summary: str


class ActionLog:
    """The `action_log` table. Writes are short transactions (WAL on SQLite, M3-01):
    a line costs no wait for the disk."""

    def __init__(self, engine: Engine, *, clock: Callable[[], datetime] | None = None) -> None:
        self._engine = engine
        self._clock = clock or (lambda: datetime.now(UTC))

    def now(self) -> str:
        return self._clock().isoformat(timespec="milliseconds")

    def decided(
        self,
        *,
        profile_id: str | None,
        tool: str,
        arguments: dict[str, Any],
        decision: str,
        reason: str,
    ) -> None:
        """A decision of `policy` (`tool_hub.audit.ActionRecorder`): its reason is the
        line's summary."""
        self.write(
            ActionLine(
                _new_id(), self.now(), profile_id, tool, arguments, decision, DECIDED,
                cut(reason),
            )
        )  # fmt: skip

    def started(
        self,
        *,
        profile_id: str | None,
        tool: str,
        arguments: dict[str, Any],
        decision: str,
    ) -> str:
        """An execution about to run, written `running`: its line id."""
        line_id = _new_id()
        self.write(
            ActionLine(line_id, self.now(), profile_id, tool, arguments, decision, RUNNING, "")
        )
        return line_id

    def finished(
        self, line_id: str, *, status: str, summary: str, arguments: dict[str, Any] | None
    ) -> None:
        self.finish(line_id, status=status, summary=cut(summary), arguments=arguments)

    def command(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        status: str = "done",
        summary: str = "",
        connection: Connection | None = None,
    ) -> None:
        """A `jarvis` command (profiles, permissions, enrolment, export): one line as the
        keyboard, `command.<tool>`, with ids only; `done` only for a whole change (AGENTS
        rule 8). Given the change's `connection`, it commits with the change, or not at
        all; alone, it waits for the write lock as long as a command does."""
        line = ActionLine(
            _new_id(), self.now(), KEYBOARD, f"command.{tool}", arguments, "allowed", status,
            summary,
        )  # fmt: skip
        if connection is None:
            values = _values(line)
            self._run(
                lambda c: c.execute(schema.action_log.insert().values(**values)),
                "write",
                wait_ms=DEFAULT_WAIT_MS,
            )
        else:
            connection.execute(schema.action_log.insert().values(**_values(line)))

    def write(self, line: ActionLine) -> None:
        """Add `line`; `ActionLogError` if it cannot be written."""
        values = _values(line)
        self._run(lambda c: c.execute(schema.action_log.insert().values(**values)), "write")

    def finish(
        self, line_id: str, *, status: str, summary: str, arguments: dict[str, Any] | None = None
    ) -> None:
        """Give a `running` line its status, its result and, for memory, the fact's id."""
        values: dict[str, Any] = {"status": status, "summary": cut(summary)}
        if arguments is not None:
            values["arguments"] = json.dumps(cut_all(arguments), ensure_ascii=False)
        table = schema.action_log
        change = update(table).where(table.c.id == line_id).values(**values)
        self._run(lambda c: c.execute(change), "finish")

    def interrupt(self) -> int:
        """At start: the lines still `running` were interrupted by a stop. They are
        marked so, never run again; returns how many."""
        table = schema.action_log
        change = (
            update(table)
            .where(table.c.status == RUNNING)
            .values(status=INTERRUPTED, summary="interrupted: Jarvis stopped while it ran")
        )
        return int(self._run(lambda c: c.execute(change).rowcount, "interrupt"))

    def expire(self, days: int) -> int:
        """At start: remove the lines older than `days`, and their approvals; returns
        how many lines."""
        oldest = (self._clock() - timedelta(days=days)).isoformat(timespec="milliseconds")
        table = schema.action_log
        old = select(table.c.id).where(table.c.at < oldest)

        def remove(connection: Connection) -> int:
            connection.execute(
                delete(schema.approval).where(schema.approval.c.action_log_id.in_(old))
            )
            return int(connection.execute(delete(table).where(table.c.at < oldest)).rowcount)

        return int(self._run(remove, "expire"))

    def lines(
        self,
        *,
        since: str | None = None,
        profile_id: str | None = None,
        about: bool = False,
        limit: int = 500,
    ) -> list[ActionLine]:
        """The latest lines, oldest first: from `since`, of `profile_id` (`GUEST`: the
        lines without one). With `about`, also the lines that name it as an argument:
        what the keyboard did to that person, kept after an erase."""
        table = schema.action_log
        query = select(table).order_by(table.c.at.desc(), table.c.id.desc()).limit(limit)
        if since is not None:
            query = query.where(table.c.at >= since)
        if profile_id == GUEST:
            query = query.where(table.c.profile_id.is_(None))
        elif profile_id is not None:
            mine = table.c.profile_id == profile_id
            if about:  # `_` and `%` match literally: `prf_%` is no wildcard
                literal = profile_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                mine = or_(mine, table.c.arguments.like(f'%"{literal}"%', escape="\\"))
            query = query.where(mine)
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [
            ActionLine(**{**row, "arguments": json.loads(row["arguments"])}) for row in rows[::-1]
        ]

    def __len__(self) -> int:
        with self._engine.connect() as connection:
            count = connection.execute(select(func.count()).select_from(schema.action_log))
            return int(count.scalar_one())

    def _run(
        self, write: Callable[[Connection], Any], what: str, *, wait_ms: int = LOCK_WAIT_MS
    ) -> Any:
        try:
            with self._engine.connect() as connection:
                raw: Any = None
                if self._engine.dialect.name == "sqlite":
                    raw = connection.connection.dbapi_connection
                    raw.execute(f"PRAGMA busy_timeout={wait_ms}")
                try:
                    connection.execution_options(sqlite_begin="IMMEDIATE")
                    with connection.begin():
                        return write(connection)
                finally:
                    if raw is not None:  # never makes a written line read as not written
                        with contextlib.suppress(sqlite3.Error):
                            raw.execute(f"PRAGMA busy_timeout={DEFAULT_WAIT_MS}")
        except (SQLAlchemyError, sqlite3.Error) as exc:
            log.warning("action log: %s failed (%s)", what, type(exc).__name__)
            raise ActionLogError(f"the action log could not {what} ({type(exc).__name__})") from exc


def _values(line: ActionLine) -> dict[str, Any]:
    arguments = json.dumps(cut_all(line.arguments), ensure_ascii=False)
    return {**line.__dict__, "summary": cut(line.summary), "arguments": arguments}


def _new_id() -> str:
    return f"act_{ULID()}"
