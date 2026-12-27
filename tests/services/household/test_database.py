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
    assert migrated.applied == ("0001", "0002", "0003", "0004", "0005")
    assert migrated.head == "0005"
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
        revision = "0003"

    def broken(config: object, revision: str) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        database.ScriptDirectory, "iterate_revisions", lambda self, upper, lower: [Revision()]
    )
    monkeypatch.setattr(database.command, "upgrade", broken)
    with pytest.raises(database.MigrationError, match="migration 0003 failed") as failed:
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
    assert database.migrate(engine).applied == (
        "0001",
        "0002",
        "0003",
        "0004",
        "0005",
    )  # the next start works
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
        revision = "0003"

    monkeypatch.setattr(
        database.ScriptDirectory, "iterate_revisions", lambda self, upper, lower: [Revision()]
    )
    monkeypatch.setattr(database.command, "upgrade", _half_done)
    with pytest.raises(database.MigrationError, match="migration 0003 failed"):
        database.migrate(engine)
    assert "half_done" not in inspect(engine).get_table_names()  # rolled back
    backup = tmp_path / "household.before-old.sqlite3"
    kept = backup.read_bytes()
    with pytest.raises(database.MigrationError, match="kept from a failed migration"):
        database.migrate(engine)
    assert backup.read_bytes() == kept
    engine.dispose()


def test_foreign_keys_are_off_while_migrating_and_a_broken_reference_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A table rebuilt by `batch_alter_table` is dropped: with foreign keys on, the drop
    # would cascade to its children inside the migration (review of M3-01).
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    with sqlite3.connect(path) as raw:
        raw.execute("UPDATE alembic_version SET version_num = 'old'")

    class Revision:
        revision = "0003"

    seen: list[int] = []

    def dangling(config: object, revision: str) -> None:
        connection = config.attributes["connection"]  # type: ignore[attr-defined]
        seen.append(connection.exec_driver_sql("PRAGMA foreign_keys").scalar())
        connection.exec_driver_sql(
            "INSERT INTO voiceprint VALUES ('vp_1', 'prf_gone', x'00', 1, 1.0, 1.0, 'now', 'm')"
        )

    monkeypatch.setattr(
        database.ScriptDirectory, "iterate_revisions", lambda self, upper, lower: [Revision()]
    )
    monkeypatch.setattr(database.command, "upgrade", dangling)
    with pytest.raises(database.MigrationError, match="breaks a reference in voiceprint"):
        database.migrate(engine)
    assert seen == [0]
    with engine.connect() as connection:  # rolled back, and foreign keys on again
        assert connection.exec_driver_sql("SELECT count(*) FROM voiceprint").scalar() == 0
    raw_connection = engine.raw_connection()
    try:
        assert raw_connection.execute("PRAGMA foreign_keys").fetchone() == (1,)
    finally:
        raw_connection.close()
    engine.dispose()


def test_a_database_from_a_newer_jarvis_is_named_not_a_traceback(tmp_path: Path) -> None:
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    with sqlite3.connect(path) as raw:
        raw.execute("UPDATE alembic_version SET version_num = 'from_the_future'")
    with pytest.raises(database.MigrationError, match="from_the_future, unknown"):
        database.migrate(engine)
    engine.dispose()


def _write_locked(path: Path) -> bool:
    """Whether another connection holds the write lock now."""
    other = sqlite3.connect(path, timeout=0)
    try:
        other.execute("BEGIN IMMEDIATE")
        return False
    except sqlite3.OperationalError:
        return True
    finally:
        other.close()


def test_a_migration_holds_the_write_lock_and_reads_the_revision_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    locked: list[bool] = []
    real = database.MigrationContext.get_current_revision

    def spy(self: object) -> str | None:
        locked.append(_write_locked(path))
        return real(self)  # type: ignore[arg-type]

    monkeypatch.setattr(database.MigrationContext, "get_current_revision", spy)
    assert database.migrate(engine).applied == ("0001", "0002", "0003", "0004", "0005")
    assert locked[0] is False and locked[1] is True  # a read first, then inside the lock
    engine.dispose()


def test_an_up_to_date_database_opens_while_another_process_writes(tmp_path: Path) -> None:
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    writer = sqlite3.connect(path)
    writer.execute("BEGIN IMMEDIATE")  # e.g. a database browser with unsaved edits
    try:
        assert database.migrate(engine).applied == ()
    finally:
        writer.rollback()
        writer.close()
    engine.dispose()


def test_a_backup_that_cannot_be_deleted_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    with sqlite3.connect(path) as raw:
        raw.execute("UPDATE alembic_version SET version_num = 'old'")
    monkeypatch.setattr(
        database.ScriptDirectory, "iterate_revisions", lambda self, upper, lower: []
    )

    def held(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("held by another program")

    monkeypatch.setattr(Path, "unlink", held)
    migrated = database.migrate(engine)
    assert migrated.kept == tmp_path / "household.before-old.sqlite3"
    engine.dispose()


def test_voiceprints_from_before_m3_03_get_no_model(tmp_path: Path) -> None:
    # A voiceprint stored at revision 0001 has no known model: "" is never compared.
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    engine.dispose()
    with sqlite3.connect(path) as raw:
        raw.execute("ALTER TABLE voiceprint DROP COLUMN model")
        raw.execute("DROP INDEX ix_action_log_status")  # from 0003
        raw.execute("ALTER TABLE household DROP COLUMN paused_since")  # from 0004
        raw.execute("DROP TABLE link_code")  # from 0005
        raw.execute("UPDATE alembic_version SET version_num = '0001'")
        raw.execute("INSERT INTO household VALUES ('home', 'now')")
        raw.execute(
            "INSERT INTO profile VALUES ('prf_1', 'home', 'Camille', 'parent', 'fr', "
            "'active', 'now')"
        )
        raw.execute("INSERT INTO voiceprint VALUES ('vp_1', 'prf_1', x'00', 1, 1.0, 1.0, 'now')")
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    assert database.migrate(engine).applied == ("0002", "0003", "0004", "0005")
    with engine.connect() as connection:
        rows = connection.exec_driver_sql("SELECT id, model FROM voiceprint").all()
    assert [tuple(row) for row in rows] == [("vp_1", "")]
    engine.dispose()


def test_the_pause_migration_keeps_the_household_unpaused(tmp_path: Path) -> None:
    # M3-07: a household from before has no pause.
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    engine.dispose()
    with sqlite3.connect(path) as raw:
        raw.execute("ALTER TABLE household DROP COLUMN paused_since")
        raw.execute("DROP TABLE link_code")
        raw.execute("UPDATE alembic_version SET version_num = '0003'")
        raw.execute("INSERT INTO household VALUES ('home', 'now')")
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    assert database.migrate(engine).applied == ("0004", "0005")
    with engine.connect() as connection:
        rows = connection.exec_driver_sql("SELECT id, paused_since FROM household").all()
    assert [tuple(row) for row in rows] == [("home", None)]
    engine.dispose()


def test_the_link_code_migration_adds_an_empty_table(tmp_path: Path) -> None:
    # M3-08: a household from before has no pending link.
    path = tmp_path / "household.sqlite3"
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    database.migrate(engine)
    engine.dispose()
    with sqlite3.connect(path) as raw:
        raw.execute("DROP TABLE link_code")
        raw.execute("UPDATE alembic_version SET version_num = '0004'")
    engine = database.open_engine(f"sqlite:///{path.as_posix()}")
    assert database.migrate(engine).applied == ("0005",)
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT * FROM link_code").all() == []
    engine.dispose()
