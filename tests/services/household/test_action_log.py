"""The action log in the household database (ticket M3-05)."""

from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import insert
from sqlalchemy.exc import IntegrityError, OperationalError

from jarvis.services.household import schema
from jarvis.services.household.action_log import ActionLog
from jarvis.services.household.store import Household, NewVoiceprint, ProfileError
from jarvis.services.tool_hub.audit import ActionLogError

NOW = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)


def household(tmp_path: Path | None = None) -> Household:
    url = f"sqlite:///{tmp_path / 'h.sqlite3'}" if tmp_path else "sqlite:///:memory:"
    opened, _ = Household.open(url)
    return opened


def at(moment: datetime, home: Household) -> ActionLog:
    return ActionLog(home.engine, clock=lambda: moment)


def test_a_decision_is_one_line_with_its_reason() -> None:
    home = household()
    log = home.action_log()
    log.decided(
        profile_id="prf_one",
        tool="kitchen.timer",
        arguments={"label": "pâtes"},
        decision="allowed",
        reason="allowed for parent",
    )
    (line,) = log.lines()
    assert (line.profile_id, line.tool, line.arguments) == (
        "prf_one",
        "kitchen.timer",
        {"label": "pâtes"},
    )
    assert (line.decision, line.status, line.summary) == (
        "allowed",
        "decided",
        "allowed for parent",
    )


def test_an_execution_runs_then_takes_its_result() -> None:
    home = household()
    log = home.action_log()
    line_id = log.started(profile_id=None, tool="memory.remember", arguments={}, decision="allowed")
    assert log.lines()[0].status == "running"
    log.finished(line_id, status="done", summary="x" * 500, arguments={"fact_id": "fct_1"})
    (line,) = log.lines()
    assert line.status == "done" and line.arguments == {"fact_id": "fct_1"}
    assert len(line.summary) == 200 and line.summary.endswith("…")


def test_an_action_running_at_a_stop_is_marked_interrupted_once() -> None:
    home = household()
    log = home.action_log()
    log.started(profile_id=None, tool="kitchen.timer", arguments={}, decision="allowed")
    done = log.started(profile_id=None, tool="kitchen.timer", arguments={}, decision="allowed")
    log.finished(done, status="done", summary="ok", arguments=None)
    assert log.interrupt() == 1
    assert [line.status for line in log.lines()] == ["interrupted", "done"]
    assert log.interrupt() == 0


def test_lines_older_than_the_retention_go_with_their_approvals() -> None:
    home = household()
    at(NOW - timedelta(days=400), home).decided(
        profile_id="prf_one", tool="t.old", arguments={}, decision="needs_approval", reason="r"
    )
    at(NOW - timedelta(days=10), home).decided(
        profile_id="prf_one", tool="t.new", arguments={}, decision="allowed", reason="r"
    )
    old = home.action_log().lines()[0]
    with home.engine.begin() as connection:
        connection.execute(
            insert(schema.approval).values(
                id="apv_1", action_log_id=old.id, status="pending", created_at=old.at
            )
        )
    assert at(NOW, home).expire(365) == 1
    assert [line.tool for line in home.action_log().lines()] == ["t.new"]
    with home.engine.connect() as connection:
        assert connection.execute(schema.approval.select()).first() is None


def test_lines_are_shown_from_a_moment_and_for_a_profile() -> None:
    home = household()
    for days, profile in ((2, "prf_one"), (1, "prf_two"), (0, "prf_one")):
        at(NOW - timedelta(days=days), home).decided(
            profile_id=profile, tool=f"t.{days}", arguments={}, decision="allowed", reason="r"
        )
    today = (NOW - timedelta(hours=1)).isoformat()
    assert [line.tool for line in home.action_log().lines(since=today)] == ["t.0"]
    assert [line.tool for line in home.action_log().lines(profile_id="prf_one")] == ["t.2", "t.0"]


def test_a_profile_s_lines_are_exported_and_erased_with_it() -> None:
    home = household()
    found = home.add("Camille", "teen", "fr")
    home.action_log().decided(
        profile_id=found.id, tool="t.x", arguments={}, decision="denied", reason="r"
    )
    home.action_log().decided(
        profile_id="prf_keyboard", tool="t.y", arguments={}, decision="allowed", reason="r"
    )
    assert [row["tool"] for row in home.export(found.id)["action_log"]] == ["t.x"]
    home.erase(found.id, tombstone=False)
    lines = home.action_log().lines()
    assert [line.tool for line in lines] == ["command.profile.add", "t.y", "command.profile.erase"]
    assert {line.profile_id for line in lines} == {"prf_keyboard"}  # the erase, by id only
    assert lines[-1].arguments == {"profile_id": found.id, "tombstone": False}
    assert lines[-1].status == "done"


def test_an_erase_kept_as_a_tombstone_is_not_logged_done() -> None:
    home = household()
    found = home.add("Camille", "teen", "fr")
    home.erase(found.id, tombstone=True)
    erased = home.action_log().lines()[-1]
    assert (erased.tool, erased.status) == ("command.profile.erase", "unverified")


def test_an_erase_and_its_line_commit_together(tmp_path: Path) -> None:
    home = household(tmp_path)
    found = home.add("Camille", "teen", "fr")
    with home.engine.begin() as connection:  # the log refuses any new line
        connection.exec_driver_sql(
            "CREATE TRIGGER no_line BEFORE INSERT ON action_log BEGIN SELECT RAISE(ABORT, 'x'); END"
        )
    with pytest.raises(IntegrityError):
        home.erase(found.id, tombstone=False)
    assert [profile.id for profile in home.profiles()] == [found.id]  # nothing erased
    home.close()


def test_no_profile_is_named_like_the_keyboard() -> None:
    with pytest.raises(ProfileError):
        household().add("Keyboard", "adult", "fr")


def test_a_line_that_cannot_be_written_raises_without_its_content(tmp_path: Path) -> None:
    home = household(tmp_path)
    home.engine.dispose()
    with home.engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE approval")
        connection.exec_driver_sql("DROP TABLE action_log")
    with pytest.raises(ActionLogError) as raised:
        home.action_log().decided(
            profile_id="prf_one", tool="t.x", arguments={"label": "secret"}, decision="allowed",
            reason="r",
        )  # fmt: skip
    assert "secret" not in str(raised.value) and "secret" not in repr(raised.value.__cause__)
    home.close()


def test_a_write_waits_briefly_for_another_process_s_lock(tmp_path: Path) -> None:
    home = household(tmp_path)
    holder = sqlite3.connect(tmp_path / "h.sqlite3", isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")  # a `jarvis` command writing
    started = time.perf_counter()
    with pytest.raises(ActionLogError):
        home.action_log().decided(
            profile_id=None, tool="t.x", arguments={}, decision="allowed", reason="r"
        )
    assert time.perf_counter() - started < 2  # not pysqlite's 5 s: the loop is not held
    holder.execute("ROLLBACK")
    holder.close()
    home.action_log().decided(
        profile_id=None, tool="t.x", arguments={}, decision="allowed", reason="r"
    )
    assert len(home.action_log()) == 1
    home.close()


def test_each_change_from_the_keyboard_is_one_line_with_ids_only() -> None:
    home = household()
    found = home.add("Camille", "teen", "fr")
    home.rename("Camille", "Camila")
    home.set_role(found.id, "adult")
    home.set_permission("child", "lists", "denied")
    home.set_permission("Camila", "home", "allowed")
    home.reset_permission("child", "lists")
    assert not home.reset_permission("child", "lists")  # nothing changed: no line
    home.enrol(found.id, [NewVoiceprint(np.ones(4, np.float32), 5.0, 0.9)], model="m", keep=10)
    lines = home.action_log().lines()
    assert [(line.tool, line.arguments) for line in lines] == [
        ("command.profile.add", {"profile_id": found.id, "role": "teen", "lang": "fr"}),
        ("command.profile.rename", {"profile_id": found.id}),
        ("command.profile.role", {"profile_id": found.id, "role": "adult"}),
        ("command.permission.set", {"target": "child", "category": "lists", "level": "denied"}),
        ("command.permission.set", {"target": found.id, "category": "home", "level": "allowed"}),
        ("command.permission.reset", {"target": "child", "category": "lists"}),
        ("command.voice.enrol", {"profile_id": found.id, "samples": 1, "reset": False}),
    ]
    assert {(line.profile_id, line.decision, line.status) for line in lines} == {
        ("prf_keyboard", "allowed", "done")
    }
    assert "Cam" not in repr(lines)  # no name, old or new


def test_a_change_and_its_line_commit_together(tmp_path: Path) -> None:
    home = household(tmp_path)
    with home.engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE approval")
        connection.exec_driver_sql("DROP TABLE action_log")
    with pytest.raises(OperationalError):
        home.add("Camille", "teen", "fr")
    assert home.profiles() == []
    home.close()


def test_a_wildcard_name_matches_no_other_line() -> None:
    home = household()
    found = home.add("Camille", "teen", "fr")
    assert home.action_log().lines(profile_id="prf_%", about=True) == []
    assert len(home.action_log().lines(profile_id=found.id, about=True)) == 1


# Parental approvals (M3-08, ADR 0021): one row per approval asked, beside the decision
# line that asked it; held in memory by the running Jarvis, refused after a restart.


def asked(home: Household, moment: datetime = NOW) -> tuple[ActionLog, str]:
    log = at(moment, home)
    line = log.decided(
        profile_id="prf_kid", tool="lists.add", arguments={}, decision="needs_approval", reason="r"
    )
    return log, log.asked(line, requested_by="prf_kid")


def test_a_decision_returns_its_line_id() -> None:
    home = household()
    line = home.action_log().decided(
        profile_id=None, tool="t.x", arguments={}, decision="allowed", reason="r"
    )
    assert [one.id for one in home.action_log().lines()] == [line]


def test_an_approval_asked_is_pending_beside_its_decision() -> None:
    home = household()
    _, approval = asked(home)
    (row,) = home.action_log().approvals()
    decision = home.action_log().lines()[0]
    assert approval.startswith("apv_") and row.id == approval
    assert (row.action_log_id, row.requested_by, row.status) == (decision.id, "prf_kid", "pending")
    assert row.created_at == NOW.isoformat(timespec="milliseconds") and row.answered_at is None


def test_the_first_answer_decides_and_a_later_one_changes_nothing() -> None:
    home = household()
    _, approval = asked(home)
    later = NOW + timedelta(minutes=2)
    assert at(later, home).answered(approval, status="allowed", answered_by="prf_mum")
    assert not at(later, home).answered(approval, status="denied", answered_by="prf_dad")
    (row,) = home.action_log().approvals()
    assert (row.status, row.answered_by) == ("allowed", "prf_mum")
    assert row.answered_at == later.isoformat(timespec="milliseconds")


def test_a_timeout_is_expired_with_nobody_answering() -> None:
    home = household()
    log, approval = asked(home)
    assert log.answered(approval, status="expired", answered_by=None)
    (row,) = home.action_log().approvals()
    assert (row.status, row.answered_by) == ("expired", None)


def test_an_answer_is_never_pending_and_an_unknown_approval_changes_nothing() -> None:
    home = household()
    log, approval = asked(home)
    with pytest.raises(ValueError):
        log.answered(approval, status="pending", answered_by="prf_mum")
    assert not log.answered("apv_unknown", status="allowed", answered_by="prf_mum")


def test_at_start_the_approvals_still_pending_expire() -> None:
    # A restart refuses them: their calls were held in memory only (ADR 0021).
    home = household()
    log, waiting = asked(home)
    _, answered = asked(home)
    log.answered(answered, status="denied", answered_by="prf_mum")
    assert at(NOW + timedelta(hours=1), home).expire_approvals() == 1
    rows = {row.id: row for row in home.action_log().approvals()}
    assert rows[waiting].status == "expired" and rows[answered].status == "denied"
    assert rows[waiting].answered_at is None and rows[waiting].answered_by is None
    assert not log.answered(waiting, status="allowed", answered_by="prf_mum")  # refused


def test_an_approval_that_cannot_be_written_is_an_action_log_error(tmp_path: Path) -> None:
    home = household(tmp_path)
    log = home.action_log()
    line = log.decided(
        profile_id=None, tool="t.x", arguments={}, decision="needs_approval", reason="r"
    )
    holder = sqlite3.connect(tmp_path / "h.sqlite3", isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")  # a `jarvis` command writing
    try:
        with pytest.raises(ActionLogError):
            log.asked(line, requested_by=None)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
