"""Profiles and the roles `policy` reads (ticket M3-01). Names are generated."""

from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import insert, update
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from jarvis.services.household import schema
from jarvis.services.household.store import Household, ProfileError, local_minute
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.shared.events import Decision, ToolCall


def household() -> Household:
    opened, _ = Household.open("sqlite:///:memory:")
    return opened


def test_a_profile_has_an_opaque_id_and_its_role() -> None:
    home = household()
    added = home.add("  Alpha   Test ", "teen", "fr")
    assert added.id.startswith("prf_") and len(added.id) == 30
    assert added.name == "Alpha Test" and added.role == "teen"
    assert home.find("alpha test") == added and home.find(added.id) == added
    assert [p.id for p in home.profiles()] == [added.id]


@pytest.mark.parametrize(("name", "role"), [("Beta", "boss"), ("", "adult"), ("x" * 81, "adult")])
def test_a_bad_role_or_name_is_refused(name: str, role: str) -> None:
    with pytest.raises(ProfileError):
        household().add(name, role, "fr")


def test_two_profiles_cannot_share_a_name() -> None:
    home = household()
    home.add("Gamma", "adult", "fr")
    with pytest.raises(ProfileError, match="already"):
        home.add("gamma", "child", "fr")
    other = home.add("Delta", "child", "fr")
    with pytest.raises(ProfileError, match="already"):
        home.rename(other.id, "GAMMA")
    assert home.rename("delta", "Epsilon").name == "Epsilon"


def test_policy_sees_a_role_change_at_its_next_decision() -> None:
    home = household()
    child = home.add("Zeta", "child", "fr")
    policy = Policy(roles=home.roles())
    assert policy.role(child.id) == "child"
    home.set_role("zeta", "parent")
    assert policy.role(child.id) == "parent"


def test_a_role_changed_by_another_process_is_seen_without_a_restart(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    running, _ = Household.open(url)  # Jarvis
    command, _ = Household.open(url)  # `jarvis profile role`, another connection
    try:
        teen = command.add("Eta", "teen", "fr")
        policy = Policy(roles=running.roles())
        assert policy.role(teen.id) == "teen"
        command.set_role(teen.id, "adult")
        assert policy.role(teen.id) == "adult"
    finally:
        running.close()
        command.close()


def test_export_holds_the_profile_s_rows_and_erase_removes_them() -> None:
    home = household()
    kept = home.add("Theta", "adult", "fr")
    gone = home.add("Iota", "child", "fr")
    with home.engine.begin() as connection:
        connection.execute(
            insert(schema.voiceprint).values(
                id="vp_1",
                profile_id=gone.id,
                vector=np.ones(192, np.float32).tobytes(),
                dimension=192,
                duration_s=3.0,
                quality=0.9,
                created_at="2026-12-11T10:00:00+00:00",
            )
        )
        for log_id, who in (("act_1", gone.id), ("act_2", kept.id)):
            connection.execute(
                insert(schema.action_log).values(
                    id=log_id,
                    at="2026-12-11T10:00:00+00:00",
                    profile_id=who,
                    tool="list_add",
                    arguments="{}",
                    decision="allowed",
                    status="done",
                    summary="",
                )
            )
        connection.execute(
            insert(schema.approval).values(
                id="apr_1",
                action_log_id="act_2",
                requested_by=kept.id,
                answered_by=gone.id,
                status="allowed",
                created_at="2026-12-11T10:00:00+00:00",
            )
        )
        connection.execute(  # asked by one of its own lines, without a requester
            insert(schema.approval).values(
                id="apr_2",
                action_log_id="act_1",
                answered_by=kept.id,
                status="denied",
                created_at="2026-12-11T10:00:00+00:00",
            )
        )
    exported = home.export(gone.id)
    assert exported["profile"][0]["name"] == "Iota"
    assert exported["voiceprint"][0]["vector"][:2] == [1.0, 1.0]
    assert [row["id"] for row in exported["action_log"]] == ["act_1"]
    # The one it answered, and the one its own line asked for.
    assert sorted(row["id"] for row in exported["approval"]) == ["apr_1", "apr_2"]

    home.erase(gone.id, tombstone=False)
    assert home.find(gone.id) is None
    after = home.export(gone.id)
    assert all(rows == [] for rows in after.values())
    # The approval it gave for someone else stays, without its id.
    assert home.export(kept.id)["approval"][0]["answered_by"] == "erased"


def test_a_tombstone_keeps_the_id_without_the_name() -> None:
    home = household()
    gone = home.add("Kappa", "teen", "fr")
    home.erase(gone.id, tombstone=True)
    stone = home.find(gone.id)
    assert stone is not None and stone.name is None and stone.status == "erased"
    assert home.profiles() == [] and gone.id not in home.roles()
    with pytest.raises(ProfileError):
        home.set_role(gone.id, "adult")


def test_unreadable_roles_make_everyone_a_guest_until_they_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    running, _ = Household.open(url)
    command, _ = Household.open(url)
    try:
        teen = command.add("Omicron", "teen", "fr")
        roles = running.roles()
        policy = Policy(roles=roles)
        assert policy.role(teen.id) == "teen"
        real = roles._connection.execute

        def locked(*args: object, **kwargs: object) -> object:
            raise OperationalError("SELECT", {}, Exception("database is locked"))

        command.set_role(teen.id, "child")  # a demotion, then a failed reload
        monkeypatch.setattr(roles._connection, "execute", locked)
        assert policy.role(teen.id) == "guest"  # fail closed, not the default parent
        assert teen.id not in roles and list(roles) == []
        monkeypatch.setattr(roles._connection, "execute", real)
        assert policy.role(teen.id) == "child"  # not the stale role
    finally:
        running.close()
        command.close()


def test_a_write_holds_the_write_lock_from_its_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A deferred transaction that read first fails at once ("database is locked") when
    # another process commits before it writes; an immediate one waits (review of M3-01).
    path = tmp_path / "household.sqlite3"
    home, _ = Household.open(f"sqlite:///{path.as_posix()}")
    locked: list[bool] = []
    real = Household._ensure_household

    def check(connection: object) -> None:
        other = sqlite3.connect(path, timeout=0)
        try:
            other.execute("BEGIN IMMEDIATE")
            locked.append(False)
        except sqlite3.OperationalError:
            locked.append(True)
        finally:
            other.close()
        real(connection)

    monkeypatch.setattr(Household, "_ensure_household", staticmethod(check))
    try:
        home.add("Pi", "adult", "fr")
    finally:
        home.close()
    assert locked == [True]


# --- Permissions (M3-05) ---------------------------------------------------------------


def test_a_cell_is_set_replaced_listed_and_reset() -> None:
    home = household()
    camille = home.add("Camille", "teen", "fr")
    assert home.set_permission("child", "lists", "denied") == "child"
    assert home.set_permission("Camille", "home", "allowed") == camille.id
    home.set_permission("child", "lists", "approval")  # replaced, not added
    assert home.changed_permissions() == [
        ("Camille", "home", "allowed"),
        ("child", "lists", "approval"),
    ]
    assert home.reset_permission("child", "lists") and not home.reset_permission("child", "lists")
    assert home.changed_permissions() == [("Camille", "home", "allowed")]


@pytest.mark.parametrize(
    ("target", "category", "level", "message"),
    [
        ("child", "teleportation", "denied", "the category is one of"),
        ("child", "lists", "maybe", "the level is one of"),
        ("Nobody", "lists", "denied", "no such profile"),
    ],
)
def test_a_bad_cell_is_refused(target: str, category: str, level: str, message: str) -> None:
    with pytest.raises(ProfileError, match=message):
        household().set_permission(target, category, level)


def test_a_cell_changed_by_another_process_applies_to_the_next_decision(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    running, _ = Household.open(url)  # Jarvis
    command, _ = Household.open(url)  # `jarvis permission set`, another connection
    try:
        kid = command.add("Eta", "child", "fr")
        policy = Policy(roles=running.roles(), overrides=running.permissions())
        lists = ToolManifest.model_validate(
            {"name": "list.add", "description": "x", "category": "lists",
             "side_effect": "reversible", "parameters": {"type": "object",
             "properties": {"item": {"type": "string"}}, "required": ["item"]}}
        )  # fmt: skip
        request = ToolCall(conversation_id="c", profile_id=kid.id, tool="list.add", lang="fr")
        assert policy.decide(request, lists).decision is Decision.ALLOWED
        command.set_permission("child", "lists", "denied")
        assert policy.decide(request, lists).decision is Decision.DENIED
        command.reset_permission("child", "lists")
        assert policy.decide(request, lists).decision is Decision.ALLOWED
    finally:
        running.close()
        command.close()


def test_erasing_a_profile_removes_its_cells() -> None:
    home = household()
    camille = home.add("Camille", "teen", "fr")
    home.set_permission(camille.id, "home", "allowed")
    home.erase(camille.id, tombstone=False)
    assert home.changed_permissions() == []


def test_a_name_cannot_be_a_role_s_and_a_role_is_matched_whatever_its_case() -> None:
    home = household()
    with pytest.raises(ProfileError, match="cannot be a role"):
        home.add("Child", "teen", "fr")
    assert home.set_permission("Child", "lists", "denied") == "child"


def test_stopping_everything_cannot_be_changed() -> None:
    with pytest.raises(ProfileError, match="stopping is never refused"):
        household().set_permission("guest", "control", "denied")


def test_unreadable_cells_deny_every_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    running, _ = Household.open(url)
    command, _ = Household.open(url)
    try:
        cells = running.permissions()
        policy = Policy(roles=running.roles(), overrides=cells)
        timers = ToolManifest.model_validate(
            {"name": "kitchen.timer", "description": "x", "category": "timers",
             "side_effect": "reversible", "parameters": {"type": "object",
             "properties": {"item": {"type": "string"}}, "required": ["item"]}}
        )  # fmt: skip
        request = ToolCall(conversation_id="c", profile_id=None, tool="kitchen.timer", lang="fr")
        assert policy.decide(request, timers).decision is Decision.ALLOWED
        command.set_permission("child", "lists", "denied")  # a write, then a failed reload

        def locked(*args: object, **kwargs: object) -> object:
            raise OperationalError("SELECT", {}, Exception("database is locked"))

        monkeypatch.setattr(cells._connection, "execute", locked)
        decision = policy.decide(request, timers)
        assert decision.decision is Decision.DENIED and "unreadable" in decision.reason
    finally:
        running.close()
        command.close()


def test_a_cell_with_an_unknown_level_is_denied() -> None:
    home = household()
    with home.engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = ON")
        connection.execute(
            insert(schema.permission).values(role="parent", category="timers", level="maybe")
        )
    cells = home.permissions()()
    assert cells is not None and cells.roles[("parent", "timers")] is Decision.DENIED


# "Stop everything" pauses Jarvis's own initiatives until a parent resumes (M3-07).


def test_a_pause_is_kept_in_the_household_row_until_resumed() -> None:
    home = household()
    assert home.paused_since() is None
    since = home.pause()
    assert home.paused_since() == since and since.endswith("+00:00")
    assert home.resume(logged=False) == since
    assert home.paused_since() is None
    assert home.resume(logged=False) is None  # not paused: nothing to lift


def test_pausing_twice_keeps_the_first_time() -> None:
    home = household()
    first = home.pause(now=datetime(2026, 12, 26, 8, 0, tzinfo=UTC))
    assert home.pause(now=datetime(2026, 12, 26, 9, 0, tzinfo=UTC)) == first
    assert home.paused_since() == "2026-12-26T08:00:00+00:00"


def test_a_pause_before_any_profile_creates_the_household_row() -> None:
    home = household()
    home.pause()
    home.add("Alpha", "parent", "fr")  # the row exists: adding a profile still works
    assert home.paused_since() is not None


def test_a_pause_survives_a_restart(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    before, _ = Household.open(url)
    since = before.pause()
    before.close()
    after, _ = Household.open(url)
    try:
        assert after.paused_since() == since
    finally:
        after.close()


def test_a_pause_lifted_by_another_process_is_seen_at_the_next_read(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    running, _ = Household.open(url)  # Jarvis
    command, _ = Household.open(url)  # `jarvis resume`
    try:
        pause = running.pause_state()
        running.pause()
        assert pause.paused()
        command.resume(logged=True)
        assert not pause.paused() and pause.since() is None
    finally:
        running.close()
        command.close()


def test_a_resume_from_the_keyboard_is_logged_and_one_by_voice_is_not() -> None:
    home = household()
    since = home.pause()
    home.resume(logged=True)
    home.pause()
    home.resume(logged=False)  # by voice: the registry logs its own lines
    lines = [(line.tool, line.arguments) for line in home.action_log().lines()]
    assert lines == [("command.resume", {"paused_since": since})]


def test_an_unreadable_pause_counts_as_paused(tmp_path: Path) -> None:
    # No initiative while it is unknown whether a parent stopped them.
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    home, _ = Household.open(url)
    pause = home.pause_state()
    try:
        with home.engine.begin() as connection:
            connection.exec_driver_sql("DROP TABLE household")
        assert pause.paused() and pause.since() is None
    finally:
        home.close()


def damage_the_pause(home: Household, value: str | bytes) -> None:
    home.pause()
    with home.engine.begin() as connection:
        connection.execute(update(schema.household).values(paused_since=value))


def test_a_damaged_empty_pause_time_is_paused_its_time_unknown() -> None:
    # Review of M3-07 PR 3c: "" is not "not paused"; the console and the voice agree.
    home = household()
    damage_the_pause(home, "")
    pause = home.pause_state()
    assert pause.paused() and pause.since() == "?"
    assert local_minute("?", "Europe/Brussels") == "an unknown time"


def test_a_pause_stored_as_bytes_is_paused_and_lifted_from_the_keyboard() -> None:
    # Only a hand edit writes bytes: still a pause, and `jarvis resume` lifts it.
    home = household()
    damage_the_pause(home, b"x")
    assert home.pause_state().since() == "?"
    assert home.resume(logged=True) == "?"
    assert home.paused_since() is None and not home.pause_state().paused()


def test_a_pause_over_a_damaged_time_writes_a_readable_one_and_holds() -> None:
    home = household()
    damage_the_pause(home, "")
    since = home.pause(now=datetime(2026, 12, 26, 8, 0, tzinfo=UTC))
    assert since == home.paused_since() == "2026-12-26T08:00:00+00:00"
    assert home.pause_state().paused()


def test_a_damaged_moment_reads_as_an_unknown_time() -> None:
    for moment in ("", "?", "not a time", "9999-12-31T23:59:59+00:00"):
        assert local_minute(moment, "Europe/Brussels") == "an unknown time"
    assert local_minute("2026-12-26T07:30:00", "Europe/Brussels") == "2026-12-26 08:30"


def test_this_process_s_own_pause_is_seen_at_once() -> None:
    home = household()
    pause = home.pause_state()
    assert not pause.paused()  # read once: kept in memory
    since = home.pause()
    assert pause.paused() and pause.since() == since
    home.resume(logged=False)
    assert not pause.paused()


# "Stop everything" by voice (M3-07 PR 3): the pause holds in memory at once, then is
# written with a bounded wait; a failed write still holds until the restart.

NOW = datetime(2026, 12, 26, 8, 0, tzinfo=UTC)


def test_a_held_pause_counts_before_it_is_written() -> None:
    home = household()
    pause = home.pause_state()
    home.hold_pause(NOW)
    assert pause.paused() and pause.since() == "2026-12-26T08:00:00+00:00"
    assert home.paused_since() is None  # not written yet


def test_a_written_pause_drops_the_hold_so_a_resume_elsewhere_lifts_it(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    running, _ = Household.open(url)
    command, _ = Household.open(url)
    try:
        pause = running.pause_state()
        running.hold_pause(NOW)
        running.pause(now=NOW, wait_ms=100)
        command.resume(logged=True)  # `jarvis resume`
        assert not pause.paused()
    finally:
        running.close()
        command.close()


def test_a_held_pause_holds_while_the_database_is_unreadable(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    home, _ = Household.open(url)
    pause = home.pause_state()
    try:
        home.hold_pause(NOW)
        with home.engine.begin() as connection:
            connection.exec_driver_sql("DROP TABLE household")
        assert pause.paused() and pause.since() == "2026-12-26T08:00:00+00:00"
    finally:
        home.close()


def test_a_resume_in_this_process_drops_the_hold() -> None:
    home = household()
    home.hold_pause(NOW)
    home.resume(logged=False)
    assert not home.pause_state().paused()


def test_a_pause_waits_for_the_write_lock_only_as_long_as_asked(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    home, _ = Household.open(url)
    other = sqlite3.connect(tmp_path / "household.sqlite3")
    try:
        other.execute("BEGIN IMMEDIATE")  # another process holds the write lock
        started = time.monotonic()
        with pytest.raises(SQLAlchemyError):
            home.pause(now=NOW, wait_ms=100)
        assert time.monotonic() - started < 2  # not pysqlite's 5 s
        assert home.pause_state().paused() is False  # nothing held by `pause` itself
    finally:
        other.rollback()
        other.close()
        home.close()


def test_a_resume_that_cannot_be_written_keeps_a_pause_held_in_memory(tmp_path: Path) -> None:
    # Review of M3-07 PR 4: "arrête tout" could not write its pause; "reprends" cannot
    # write either: Jarvis says it stays paused, and it does.
    url = f"sqlite:///{(tmp_path / 'household.sqlite3').as_posix()}"
    home, _ = Household.open(url)
    other = sqlite3.connect(tmp_path / "household.sqlite3")
    try:
        home.hold_pause(NOW)
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(SQLAlchemyError):
            home.resume(logged=False, wait_ms=100)
        assert home.pause_state().paused()
    finally:
        other.rollback()
        other.close()
        home.close()


def test_a_resume_of_a_pause_held_only_in_memory_says_since_when() -> None:
    # Its write failed: lifting it is still lifting a pause (rule 8: not "not paused").
    home = household()
    home.hold_pause(NOW)
    assert home.resume(logged=False) == "2026-12-26T08:00:00+00:00"
    assert home.action_log().lines() == []  # by voice: the registry logs its own lines


def test_a_pause_held_only_in_memory_lifted_from_the_keyboard_is_logged() -> None:
    # Review of M3-07 PR 4: an in-process console (M6) lifting it writes its line too.
    home = household()
    home.hold_pause(NOW)
    assert home.resume(logged=True) == "2026-12-26T08:00:00+00:00"
    lines = [(line.tool, line.arguments) for line in home.action_log().lines()]
    assert lines == [("command.resume", {"paused_since": "2026-12-26T08:00:00+00:00"})]
    assert not home.pause_state().paused()


def test_a_pause_written_after_it_was_held_keeps_the_held_time() -> None:
    home = household()
    home.hold_pause(NOW)
    later = datetime(2026, 12, 26, 9, 0, tzinfo=UTC)
    assert home.pause(now=later) == "2026-12-26T08:00:00+00:00"
