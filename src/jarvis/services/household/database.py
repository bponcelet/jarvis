"""Open the household database and bring its schema up to date (ticket M3-01).

SQLite now, PostgreSQL later by the connection string alone (ADR 0019). The URL is a
secret: it is never logged, only a SQLite file's path is shown.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import URL, Engine, create_engine, event
from sqlalchemy.pool import StaticPool

log = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).resolve().parents[4] / "migrations"
MEMORY = ":memory:"


class MigrationError(RuntimeError):
    """A migration failed; the message names it and the backup kept."""


@dataclass(frozen=True)
class Migrated:
    applied: tuple[str, ...]  # the revisions applied, oldest first
    head: str


def open_engine(url: str) -> Engine:
    """An engine for `url`. SQLite gets foreign keys, WAL and `synchronous=NORMAL`, so a
    log line does not wait for the disk (M3-05); its folder is created."""
    if not url.startswith("sqlite"):
        return create_engine(url)
    engine_url = create_engine(url).url  # parse only
    database = engine_url.database or MEMORY
    if database == MEMORY:
        # One connection, shared: each new connection to ":memory:" is another database.
        engine = create_engine(url, poolclass=StaticPool, connect_args={"check_same_thread": False})
    else:
        Path(database).parent.mkdir(parents=True, exist_ok=True)
        # `policy` reads the roles from the thread that runs the turn.
        engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _pragmas(connection: Any, _record: Any) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        if database != MEMORY:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    return engine


def sqlite_path(engine: Engine) -> Path | None:
    """The SQLite file behind `engine`; None for memory or another database."""
    if engine.dialect.name != "sqlite":
        return None
    database = engine.url.database
    return None if not database or database == MEMORY else Path(database)


def where(url: URL) -> str:
    """Where the database is, for the operator, without the URL's secret."""
    if url.get_backend_name() == "sqlite":
        return "memory" if url.database in (None, "", MEMORY) else str(url.database)
    return f"the {url.get_backend_name()} database {url.database or ''}".rstrip()


def _config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    return config


def migrate(engine: Engine) -> Migrated:
    """Apply pending migrations, one at a time. A SQLite file is backed up first (SQLite's
    backup API, safe with WAL); the backup is deleted on success, so it keeps no erased
    profile, and kept if a migration fails."""
    config = _config()
    script = ScriptDirectory.from_config(config)
    head = script.get_current_head()
    assert head is not None  # the repository ships at least one migration
    with engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    if current == head:
        return Migrated((), head)
    pending = [rev.revision for rev in script.iterate_revisions(head, current or "base")][::-1]
    backup = _backup(engine, current) if current is not None else None
    for revision in pending:
        try:
            with engine.begin() as connection:
                config.attributes["connection"] = connection
                command.upgrade(config, revision)
        except Exception as exc:
            kept = f"; the database before it is kept in {backup}" if backup else ""
            raise MigrationError(
                f"migration {revision} failed ({type(exc).__name__}: {exc}){kept}"
            ) from exc
        finally:
            config.attributes.pop("connection", None)
    if backup is not None:
        backup.unlink(missing_ok=True)
    log.info("household database migrated to %s (%d applied)", head, len(pending))
    return Migrated(tuple(pending), head)


def _backup(engine: Engine, current: str) -> Path | None:
    path = sqlite_path(engine)
    if path is None or not path.exists():
        return None
    backup = path.with_name(f"{path.stem}.before-{current}{path.suffix}")
    source = sqlite3.connect(path)
    try:
        target = sqlite3.connect(backup)
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    return backup
