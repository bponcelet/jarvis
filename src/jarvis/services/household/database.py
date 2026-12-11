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
from alembic.script.revision import RevisionError
from alembic.util.exc import CommandError
from sqlalchemy import URL, Connection, Engine, create_engine, event, make_url
from sqlalchemy.exc import SQLAlchemyError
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
    # A backup that could not be deleted: it holds every profile, the operator must know.
    kept: Path | None = None


def open_engine(url: str) -> Engine:
    """An engine for `url`. SQLite gets foreign keys, WAL and `synchronous=NORMAL`, so a
    log line does not wait for the disk (M3-05); its folder is created.

    Errors never carry their SQL parameters (`hide_parameters`): they may hold names.
    """
    if not url.startswith("sqlite"):
        return create_engine(url, hide_parameters=True)
    database = make_url(url).database or MEMORY
    # `policy` reads the roles from the event loop's thread; `LiveRoles` holds a lock.
    options: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
    if database == MEMORY:
        # One connection, shared: each new connection to ":memory:" is another database.
        options["poolclass"] = StaticPool
    else:
        Path(database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, hide_parameters=True, **options)

    @event.listens_for(engine, "connect")
    def _pragmas(connection: Any, _record: Any) -> None:
        # The driver's own transactions commit DDL at once: Jarvis begins them itself
        # (below), so a failed migration rolls back whole (SQLAlchemy's pysqlite recipe).
        connection.isolation_level = None
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        # An erased name or voiceprint is overwritten, not left in free pages.
        cursor.execute("PRAGMA secure_delete=ON")
        if database != MEMORY:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    @event.listens_for(engine, "begin")
    def _begin(connection: Any) -> None:
        # A write takes the write lock at once (`sqlite_begin="IMMEDIATE"`), so it waits
        # for another process instead of failing when its read snapshot goes stale.
        mode = connection.get_execution_options().get("sqlite_begin", "DEFERRED")
        if mode not in ("DEFERRED", "IMMEDIATE", "EXCLUSIVE"):
            raise ValueError(f"sqlite_begin: {mode!r}")
        connection.exec_driver_sql(f"BEGIN {mode}")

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
    """Apply pending migrations, in one transaction: on SQLite too, a failure rolls back
    every statement. A SQLite file is backed up first (SQLite's backup API, safe with WAL);
    the backup is deleted on success, so it keeps no erased profile, and kept if a
    migration fails. A backup kept from an earlier failure is never overwritten.

    An up-to-date database is only read. Otherwise, on SQLite, the transaction is
    `BEGIN IMMEDIATE` (one migrating process at a time, the revision read again inside
    it), and foreign keys are off while it runs, as SQLite requires for a table rebuilt by
    `batch_alter_table`: otherwise dropping the old table would cascade to its children.
    `PRAGMA foreign_key_check` must then find nothing broken.

    Every failure is a `MigrationError`, its message free of SQL parameters.
    """
    try:
        return _migrate(engine)
    except MigrationError:
        raise
    except (SQLAlchemyError, sqlite3.Error, OSError) as exc:
        raise MigrationError(
            f"the household database could not be opened or migrated ({type(exc).__name__})"
        ) from exc


def _migrate(engine: Engine) -> Migrated:
    config = _config()
    script = ScriptDirectory.from_config(config)
    head = script.get_current_head()
    assert head is not None  # the repository ships at least one migration
    with engine.connect() as connection:  # a read: readers are never blocked (WAL)
        if MigrationContext.configure(connection).get_current_revision() == head:
            return Migrated((), head)
    sqlite = engine.dialect.name == "sqlite"
    backup: Path | None = None
    with engine.connect() as connection:
        connection.execution_options(sqlite_begin="IMMEDIATE")
        raw: Any = connection.connection.dbapi_connection
        if sqlite:
            raw.execute("PRAGMA foreign_keys=OFF")  # outside a transaction, or ignored
        try:
            with connection.begin():
                current = MigrationContext.configure(connection).get_current_revision()
                if current == head:  # another process migrated it meanwhile
                    return Migrated((), head)
                try:
                    revisions = script.iterate_revisions(head, current or "base")
                    pending = [rev.revision for rev in revisions][::-1]
                except (CommandError, RevisionError) as exc:
                    raise MigrationError(
                        f"the database is at revision {current}, unknown to this version "
                        "of Jarvis: was it started by a newer one?"
                    ) from exc
                backup = _backup(engine, current) if current is not None else None
                kept = f"; the database before it is kept in {backup}" if backup else ""
                config.attributes["connection"] = connection
                for revision in pending:
                    try:
                        command.upgrade(config, revision)
                    except Exception as exc:
                        raise MigrationError(
                            f"migration {revision} failed ({type(exc).__name__}: {exc}){kept}"
                        ) from exc
                if sqlite:
                    broken = connection.exec_driver_sql("PRAGMA foreign_key_check").first()
                    if broken is not None:
                        raise MigrationError(
                            f"migration {pending[-1]} breaks a reference in {broken[0]}{kept}"
                        )
        finally:
            config.attributes.pop("connection", None)
            if sqlite:
                _foreign_keys_on(connection, raw)
    left = None
    if backup is not None:
        try:
            backup.unlink(missing_ok=True)
        except OSError as exc:  # Windows: another program holds it
            log.warning("could not delete the backup %s (%s)", backup.name, type(exc).__name__)
            left = backup  # shown to the operator: it holds every profile
    log.info("household database migrated to %s (%d applied)", head, len(pending))
    return Migrated(tuple(pending), head, left)


def _foreign_keys_on(connection: Connection, raw: Any) -> None:
    """Foreign keys on again; a connection where they stay off never goes back to the
    pool (a failed COMMIT or ROLLBACK leaves it in a transaction, where the pragma is
    ignored without an error)."""
    try:
        raw.execute("PRAGMA foreign_keys=ON")
        restored = raw.execute("PRAGMA foreign_keys").fetchone() == (1,)
    except sqlite3.Error:
        restored = False
    if not restored:
        connection.invalidate()


def _backup(engine: Engine, current: str) -> Path | None:
    path = sqlite_path(engine)
    if path is None or not path.exists():
        return None
    backup = path.with_name(f"{path.stem}.before-{current}{path.suffix}")
    if backup.exists():
        # Kept by a failed migration: never overwritten, the operator decides.
        raise MigrationError(
            f"{backup} is kept from a failed migration: restore it over {path.name}, "
            "or delete it, then start again"
        )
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
