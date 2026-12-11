"""The household database's migrations (ticket M3-01)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect, make_url

from jarvis.services.household import database, schema


def test_migrations_create_every_table_on_an_empty_database() -> None:
    engine = database.open_engine("sqlite:///:memory:")
    migrated = database.migrate(engine)
    assert migrated.applied == ("0001",) and migrated.head == "0001"
    tables = set(inspect(engine).get_table_names())
    assert {t.name for t in schema.metadata.sorted_tables} <= tables


def test_migrations_and_the_schema_agree() -> None:
    engine = database.open_engine("sqlite:///:memory:")
    database.migrate(engine)
    with engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), schema.metadata)
    assert diff == []


def test_an_up_to_date_database_is_left_as_it_is() -> None:
    engine = database.open_engine("sqlite:///:memory:")
    database.migrate(engine)
    assert database.migrate(engine).applied == ()


def test_a_file_is_backed_up_before_a_migration_and_the_backup_removed_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "data" / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    assert path.exists() and not list(path.parent.glob("*.before-*"))
    with sqlite3.connect(path) as raw:  # pretend the file is one migration behind
        raw.execute("UPDATE alembic_version SET version_num = 'old'")
    backups: list[Path] = []
    real = database._backup

    def spy(engine: object, current: str) -> Path | None:
        found = real(engine, current)  # type: ignore[arg-type]
        assert found is not None and found.exists()
        backups.append(found)
        return found

    monkeypatch.setattr(database, "_backup", spy)
    monkeypatch.setattr(
        database.ScriptDirectory, "iterate_revisions", lambda self, upper, lower: []
    )
    database.migrate(engine)
    assert backups and not backups[0].exists()  # deleted on success
    engine.dispose()


def test_a_failed_migration_names_itself_and_keeps_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    with sqlite3.connect(path) as raw:
        raw.execute("UPDATE alembic_version SET version_num = 'old'")

    class Revision:
        revision = "0002"

    def broken(config: object, revision: str) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        database.ScriptDirectory, "iterate_revisions", lambda self, upper, lower: [Revision()]
    )
    monkeypatch.setattr(database.command, "upgrade", broken)
    with pytest.raises(database.MigrationError, match="migration 0002 failed") as failed:
        database.migrate(engine)
    assert "before-old" in str(failed.value)
    assert (tmp_path / "household.before-old.sqlite3").exists()
    engine.dispose()


def test_where_never_shows_a_password() -> None:
    url = make_url("postgresql://jarvis:secret@localhost/jarvis")
    assert "secret" not in database.where(url) and "jarvis" in database.where(url)
    assert database.where(make_url("sqlite:///data/household.sqlite3")) == "data/household.sqlite3"


def _half_done(config: object, revision: str) -> None:
    """A migration that fails after its first statement."""
    connection = config.attributes["connection"]  # type: ignore[attr-defined]
    connection.exec_driver_sql("CREATE TABLE half_done (x INTEGER)")
    raise RuntimeError("disk full")


def test_a_first_migration_that_fails_halfway_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    monkeypatch.setattr(database.command, "upgrade", _half_done)
    with pytest.raises(database.MigrationError, match="migration 0001 failed"):
        database.migrate(engine)
    assert "half_done" not in inspect(engine).get_table_names()
    monkeypatch.undo()
    assert database.migrate(engine).applied == ("0001",)  # the next start works
    engine.dispose()


def test_a_retry_never_overwrites_the_backup_kept_by_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    with sqlite3.connect(path) as raw:
        raw.execute("UPDATE alembic_version SET version_num = 'old'")

    class Revision:
        revision = "0002"

    monkeypatch.setattr(
        database.ScriptDirectory, "iterate_revisions", lambda self, upper, lower: [Revision()]
    )
    monkeypatch.setattr(database.command, "upgrade", _half_done)
    with pytest.raises(database.MigrationError, match="migration 0002 failed"):
        database.migrate(engine)
    assert "half_done" not in inspect(engine).get_table_names()  # rolled back
    backup = tmp_path / "household.before-old.sqlite3"
    kept = backup.read_bytes()
    with pytest.raises(database.MigrationError, match="kept from a failed migration"):
        database.migrate(engine)
    assert backup.read_bytes() == kept
    engine.dispose()
