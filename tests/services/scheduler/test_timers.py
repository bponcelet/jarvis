"""Named timers that ring until "stop" (ticket P-05). Short real durations, no audio."""

from __future__ import annotations

import asyncio
import itertools
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from jarvis.services.scheduler.timers import LATE_S, Timer, Timers, TimerStore, timer_key


class Rings:
    def __init__(self, *, fail: bool = False) -> None:
        self.rings: list[str] = []
        self.fail = fail

    async def __call__(self, timer: Timer) -> None:
        self.rings.append(timer.label)
        if self.fail:
            raise RuntimeError("the speaker is gone")


def timers(rings: Rings, interval: float = 0.05, timeout: float = 1.0) -> Timers:
    return Timers(rings, ring_interval_s=interval, ring_timeout_s=timeout)


async def test_a_timer_rings_when_it_ends_and_repeats_until_stopped() -> None:
    rings = Rings()
    clock = timers(rings)
    clock.start("pâtes", 0.05, "fr")
    assert [t.label for t, _ in clock.active()] == ["pâtes"] and clock.ringing() == []

    await asyncio.sleep(0.2)
    assert rings.rings.count("pâtes") >= 2  # repeats
    assert [t.label for t in clock.ringing()] == ["pâtes"]

    stopped = clock.stop_ringing()
    assert [t.label for t in stopped] == ["pâtes"]
    count = len(rings.rings)
    await asyncio.sleep(0.15)
    assert len(rings.rings) == count  # silent after "stop"
    assert clock.active() == [] and clock.ringing() == []
    await clock.close()


async def test_a_ringing_timer_stops_by_itself_after_the_timeout() -> None:
    rings = Rings()
    clock = timers(rings, interval=0.05, timeout=0.2)
    clock.start("œufs", 0.01, "fr")
    await asyncio.sleep(0.45)
    assert 3 <= len(rings.rings) <= 6
    assert clock.ringing() == []
    await clock.close()


async def test_a_cancelled_timer_never_rings() -> None:
    rings = Rings()
    clock = timers(rings)
    clock.start("pâtes", 0.05, "fr")
    cancelled = clock.cancel("Pâtes")  # labels match without case
    await asyncio.sleep(0.12)
    assert cancelled is not None and cancelled.label == "pâtes"
    assert rings.rings == [] and clock.active() == []
    assert clock.cancel("pâtes") is None
    await clock.close()


async def test_starting_a_timer_with_the_same_label_restarts_it() -> None:
    clock = timers(Rings())
    clock.start("pâtes", 10, "fr")
    clock.start("pâtes", 20, "fr")
    ((timer, remaining),) = clock.active()
    assert timer.duration_s == 20 and remaining == pytest.approx(20, abs=1)
    await clock.close()


async def test_several_timers_run_side_by_side() -> None:
    rings = Rings()
    clock = timers(rings)
    clock.start("pâtes", 0.03, "fr")
    clock.start("riz", 10, "fr")
    await asyncio.sleep(0.1)
    assert [t.label for t in clock.ringing()] == ["pâtes"]
    assert [t.label for t, _ in clock.active()] == ["riz"]
    await clock.close()


async def test_a_failing_ring_does_not_stop_the_timer_loop() -> None:
    rings = Rings(fail=True)
    clock = timers(rings)
    clock.start("pâtes", 0.01, "fr")
    await asyncio.sleep(0.15)
    assert len(rings.rings) >= 2
    await clock.close()


async def test_close_cancels_everything() -> None:
    rings = Rings()
    clock = timers(rings)
    clock.start("pâtes", 0.05, "fr")
    await clock.close()
    await asyncio.sleep(0.1)
    assert rings.rings == [] and clock.active() == []


def test_durations_are_checked() -> None:
    clock = timers(Rings())
    with pytest.raises(ValueError):
        clock.start("pâtes", 0, "fr")
    with pytest.raises(ValueError):
        clock.start("  ", 10, "fr")


# M2-03: the timers live in the plugin's process and survive a crash.


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


async def test_stored_timers_resume_after_a_restart() -> None:
    store, clock, rings = TimerStore(":memory:"), Clock(), Rings()
    before = Timers(rings, ring_interval_s=0.05, ring_timeout_s=1.0, store=store, clock=clock)
    started = before.start("pâtes", 600, "fr")
    await before.close()  # the plugin stops: the timer stays stored
    clock.now += 100
    after = Timers(rings, ring_interval_s=0.05, ring_timeout_s=1.0, store=store, clock=clock)
    await after.restore()
    ((timer, remaining),) = after.active()
    assert (timer.id, timer.label, round(remaining), timer.late) == (
        started.id,
        "pâtes",
        500,
        False,
    )
    await after.close()


async def test_a_timer_that_ended_during_a_crash_rings_late_within_ten_minutes() -> None:
    store, clock, rings = TimerStore(":memory:"), Clock(), Rings()
    before = Timers(rings, ring_interval_s=0.05, ring_timeout_s=1.0, store=store, clock=clock)
    before.start("œufs", 60, "fr")
    await before.close()
    clock.now += 60 + LATE_S - 1
    after = Timers(rings, ring_interval_s=0.05, ring_timeout_s=1.0, store=store, clock=clock)
    await after.restore()
    await asyncio.sleep(0.02)
    assert rings.rings == ["œufs"] and after.ringing()[0].late
    after.stop_ringing()
    assert store.all() == []
    await after.close()


async def test_a_timer_that_ended_long_ago_is_reported_missed_not_rung() -> None:
    store, clock, rings, missed = TimerStore(":memory:"), Clock(), Rings(), Rings()
    before = Timers(rings, ring_interval_s=0.05, ring_timeout_s=1.0, store=store, clock=clock)
    before.start("gâteau", 60, "fr")
    await before.close()
    clock.now += 60 + LATE_S + 1
    after = Timers(
        rings, ring_interval_s=0.05, ring_timeout_s=1.0, store=store, clock=clock, on_missed=missed
    )
    await after.restore()
    await asyncio.sleep(0.02)
    assert rings.rings == [] and missed.rings == ["gâteau"] and store.all() == []
    await after.close()


async def test_stop_by_ring_id_leaves_the_others_ringing() -> None:
    rings = Rings()
    clock = timers(rings)
    pasta = clock.start("pâtes", 0.01, "fr")
    clock.start("œufs", 0.01, "fr")
    await asyncio.sleep(0.05)
    assert [t.label for t in clock.stop_ringing({pasta.id})] == ["pâtes"]
    assert [t.label for t in clock.ringing()] == ["œufs"]
    await clock.close()


async def test_finished_stopped_and_cancelled_timers_leave_the_store() -> None:
    store, rings = TimerStore(":memory:"), Rings()
    clock = Timers(rings, ring_interval_s=0.02, ring_timeout_s=0.05, store=store)
    clock.start("a", 0.01, "fr")  # rings to its timeout
    clock.start("b", 600, "fr")
    clock.cancel("b")
    await asyncio.sleep(0.2)
    assert store.all() == []
    await clock.close()


class FakeTime:
    """A clock that `sleep` moves forward at once: minutes of rings in milliseconds."""

    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.rings: list[tuple[str, float]] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


def on_fake_time(
    fake: FakeTime, store: TimerStore | None = None, stop_after: int | None = None
) -> Timers:
    async def ring(timer: Timer) -> None:
        fake.rings.append((timer.label, fake.now))
        if stop_after is not None and len(fake.rings) == stop_after:
            clock.stop_ringing({timer.id})

    clock = Timers(
        ring, ring_interval_s=10, ring_timeout_s=300, store=store, clock=fake, sleep=fake.sleep
    )
    return clock


async def settle() -> None:
    for _ in range(200):
        await asyncio.sleep(0)


async def test_on_a_fake_clock_a_timer_rings_at_its_end_and_repeats_until_the_timeout() -> None:
    fake = FakeTime()
    clock = on_fake_time(fake)
    clock.start("pâtes", 600, "fr")
    ends = fake.now + 600
    await settle()
    times = [at for _, at in fake.rings]
    assert times[0] - ends < 1.0  # within 1 s of its end
    assert [round(b - a) for a, b in itertools.pairwise(times)] == [10] * 30  # repeats
    assert times[-1] - ends <= 300 and clock.ringing() == []  # 5 min, then silent
    await clock.close()


async def test_on_a_fake_clock_stop_silences_the_timer() -> None:
    fake = FakeTime()
    clock = on_fake_time(fake, stop_after=3)
    clock.start("œufs", 180, "fr")
    await settle()
    assert len(fake.rings) == 3 and clock.ringing() == [] and clock.active() == []
    await clock.close()


async def test_a_restart_between_two_rings_waits_for_the_next_beat() -> None:
    # Review of M2-07: rings resume on their beat; a reminder is never told one more time.
    store, fake = TimerStore(":memory:"), FakeTime()
    start = fake.now
    store.save(Timer("riz", 60, "fr", ends_at=start - 34, rang_at=start - 34))
    after = on_fake_time(fake, store)
    await after.restore()
    await settle()
    times = [at for _, at in fake.rings]
    assert times[0] == start + 6  # 40 s after the first ring, not at once
    await after.close()


async def test_a_restart_in_the_last_ring_s_grace_reports_it_unanswered_after_it() -> None:
    store, fake = TimerStore(":memory:"), FakeTime()
    start = fake.now
    unanswered: list[float] = []

    async def report(timer: Timer) -> None:
        unanswered.append(fake.now)

    async def ring(timer: Timer) -> None:
        fake.rings.append((timer.label, fake.now))

    # A window of 295 s: the last ring at 290 s, its grace until 300 s; back at 292 s.
    store.save(Timer("riz", 60, "fr", ends_at=start - 292, rang_at=start - 292))
    after = Timers(
        ring, ring_interval_s=10, ring_timeout_s=295, store=store, clock=fake,
        sleep=fake.sleep, on_unanswered=report,
    )  # fmt: skip
    await after.restore()
    await settle()
    assert fake.rings == [] and unanswered == [start + 8]  # the grace, then told
    await after.close()


async def test_a_timer_ringing_when_the_plugin_stops_rings_on_for_the_rest_of_its_window() -> None:
    store, fake = TimerStore(":memory:"), FakeTime()
    rings: list[Timer] = []

    async def ring(timer: Timer) -> None:
        rings.append(timer)
        if len(rings) == 3:
            await asyncio.Event().wait()  # the plugin dies while it rings

    before = Timers(
        ring, ring_interval_s=10, ring_timeout_s=300, store=store, clock=fake, sleep=fake.sleep
    )
    before.start("riz", 60, "fr")
    await settle()
    await before.close()
    fake.now += 100  # back 100 s later, 120 s after the first ring

    after = on_fake_time(fake, store)
    await after.restore()
    await settle()
    assert not any(timer.late for timer in rings)
    times = [at for _, at in fake.rings]
    assert times[0] == 1_000_180.0 and times[-1] == 1_000_060.0 + 300  # the rest of 5 min
    assert store.all() == []

    fake.now += 10_000  # a later restart: it was heard, never "missed"
    missed: list[Timer] = []

    async def report(timer: Timer) -> None:
        missed.append(timer)

    store.save(Timer("riz", 60, "fr", ends_at=fake.now - 2000, rang_at=fake.now - 1990))
    again = Timers(
        ring, ring_interval_s=10, ring_timeout_s=300, store=store, clock=fake, on_missed=report
    )
    await again.restore()
    assert missed == [] and store.all() == []
    await after.close()
    await again.close()


def test_a_hyphen_is_a_space_in_a_timer_name() -> None:
    # Review of M2-04: the fast path hears "micro ondes", the model writes "micro-ondes".
    assert timer_key("Micro-ondes") == timer_key("micro  ondes") == "micro ondes"


# Unanswered (Ben, after M2-06): reported once, on timeout only, after a grace interval.


def unanswered_on(
    fake: FakeTime, store: TimerStore | None = None, stop_after: int | None = None
) -> tuple[Timers, list[float]]:
    told: list[float] = []

    async def unanswered(timer: Timer) -> None:
        told.append(fake.now)

    clock = on_fake_time(fake, store, stop_after)
    clock._on_unanswered = unanswered  # the same timers, with a report
    return clock, told


async def test_a_timer_nobody_stops_is_reported_once_after_a_last_interval() -> None:
    fake = FakeTime()
    clock, told = unanswered_on(fake)
    clock.start("pâtes", 60, "fr")
    await settle()
    assert len(told) == 1 and told[0] - fake.rings[-1][1] == 10  # time to answer the last
    await clock.close()


async def test_a_timer_stopped_after_its_last_ring_is_not_reported() -> None:
    fake = FakeTime()
    clock, told = unanswered_on(fake, stop_after=30)  # the last ring of a 300 s window
    clock.start("pâtes", 60, "fr")
    await settle()
    assert len(fake.rings) == 30 and told == [] and clock.ringing() == []
    await clock.close()


async def test_a_timer_cancelled_while_it_rings_is_not_reported() -> None:
    fake = FakeTime()
    told: list[Timer] = []

    async def ring(timer: Timer) -> None:
        fake.rings.append((timer.label, fake.now))
        if len(fake.rings) == 2:
            clock.cancel("pâtes")

    async def unanswered(timer: Timer) -> None:
        told.append(timer)

    clock = Timers(
        ring,
        ring_interval_s=10,
        ring_timeout_s=300,
        on_unanswered=unanswered,
        clock=fake,
        sleep=fake.sleep,
    )
    clock.start("pâtes", 60, "fr")
    await settle()
    assert len(fake.rings) == 2 and told == []
    await clock.close()


async def test_a_failing_report_still_forgets_the_timer() -> None:
    store, fake = TimerStore(":memory:"), FakeTime()
    clock = on_fake_time(fake, store)

    async def broken(timer: Timer) -> None:
        raise RuntimeError("no publisher")

    clock._on_unanswered = broken
    clock.start("pâtes", 60, "fr")
    await settle()
    assert store.all() == [] and clock.ringing() == []
    await clock.close()


async def test_a_timer_that_timed_out_while_stopped_is_reported_at_start() -> None:
    store, fake = TimerStore(":memory:"), FakeTime()
    store.save(Timer("réveil", 60, "fr", ends_at=fake.now - 3600, rang_at=fake.now - 3600))
    clock, told = unanswered_on(fake, store)
    await clock.restore()
    assert len(told) == 1 and store.all() == []
    await clock.close()


# An erasure (M3-06) may run in a data command beside the running Jarvis: both open the
# same file, and the running one forgets what the command erased (reviews of PR 87).


class RingSpy:
    def __init__(self) -> None:
        self.rings: list[str] = []
        self.unanswered: list[str] = []
        self.on_first: Callable[[], object] | None = None

    async def __call__(self, timer: Timer) -> None:
        self.rings.append(timer.label)
        if len(self.rings) == 1 and self.on_first is not None:
            self.on_first()

    async def nobody_answered(self, timer: Timer) -> None:
        self.unanswered.append(timer.label)


class SideBySide:
    """The running Jarvis's timers and a data command's, on one file."""

    def __init__(self, path: Path, fake: FakeTime, ring: RingSpy, timeout: float = 300) -> None:
        self.path = path
        self.stores = [TimerStore(path), TimerStore(path)]
        self.running = Timers(
            ring,
            ring_interval_s=10,
            ring_timeout_s=timeout,
            store=self.stores[0],
            on_unanswered=ring.nobody_answered,
            clock=fake,
            sleep=fake.sleep,
        )
        self.command = Timers(
            ring, ring_interval_s=10, ring_timeout_s=timeout, store=self.stores[1], clock=fake
        )

    def stored(self) -> list[str]:
        store = TimerStore(self.path)
        try:
            return [timer.label for timer in store.all()]
        finally:
            store.close()

    async def close(self) -> None:
        await self.running.close()
        for store in self.stores:
            store.close()


async def test_a_timer_erased_beside_the_running_jarvis_neither_rings_nor_comes_back(
    tmp_path: Path,
) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("label of prf_a", 600, "fr", profile_id="prf_a")
    both.running.start("household", 600, "fr")
    assert both.command.erase("prf_a") == 1
    await settle()
    assert ring.rings[0] == "household" and "label of prf_a" not in ring.rings
    await both.close()
    assert both.stored() == []  # the household's rang out


async def test_a_ringing_timer_erased_beside_the_running_jarvis_stops_and_stays_gone(
    tmp_path: Path,
) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("label of prf_a", 600, "fr", profile_id="prf_a")
    ring.on_first = lambda: both.command.erase("prf_a")
    await settle()
    assert ring.rings == ["label of prf_a"]  # erased during its first ring: no other
    assert both.running.ringing() == [] and both.running.active() == []
    await both.close()
    assert both.stored() == []


async def test_an_alarm_erased_beside_the_running_jarvis_does_not_stand_for_a_new_one(
    tmp_path: Path,
) -> None:
    # Review of PR 87: the erased alarm, still in memory, answered "already set" for
    # another member's alarm at the same moment, then dropped it without a ring.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    at = fake.now + 3600
    both.running.set_alarm(at, "fr", profile_id="prf_a")
    assert both.command.erase("prf_a") == 1
    alarm, new = both.running.set_alarm(at, "fr", profile_id="prf_b")
    assert new and alarm.profile_id == "prf_b"
    assert both.running.every("alarm") == [alarm]
    await settle()
    assert ring.rings and set(ring.rings) == {alarm.label}  # it rings
    await both.close()


READS: dict[str, Callable[[Timers], object]] = {
    "every": lambda timers: [timer.label for timer in timers.every(None)],
    "reminders": lambda timers: [timer.label for timer in timers.every("reminder")],
    "active": lambda timers: [timer.label for timer, _ in timers.active()],
    "owned_by": lambda timers: [timer.label for timer in timers.owned_by("prf_a")],
    "cancel": lambda timers: timers.cancel("timer of prf_a"),
    "ringing": lambda timers: [timer.label for timer in timers.ringing(None)],
    "stop_ringing": lambda timers: [timer.label for timer in timers.stop_ringing()],
}
AFTER_ERASURE = {
    "every": ["household"],
    "reminders": [],
    "active": ["household"],
    "owned_by": ["household"],
    "cancel": None,
    "ringing": [],
    "stop_ringing": [],
}


@pytest.mark.parametrize("read", sorted(READS))
async def test_what_was_erased_beside_the_running_jarvis_is_no_longer_read(
    tmp_path: Path, read: str
) -> None:
    # Review of PR 87: a reminder's text could be listed to anyone until its moment.
    # Each read is the first after the erasure: each forgets what was erased.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.set_at(fake.now + 3600, "fr", "reminder", "label of prf_a", profile_id="prf_a")
    both.running.start("timer of prf_a", 600, "fr", profile_id="prf_a")
    both.running.start("household", 600, "fr")
    assert both.command.erase("prf_a") == 2
    assert READS[read](both.running) == AFTER_ERASURE[read]
    await both.close()


async def test_a_timer_erased_between_the_check_and_its_ring_is_not_written_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("label of prf_a", 600, "fr", profile_id="prf_a")
    monkeypatch.setattr(both.stores[0], "holds", lambda timer_id: True)  # checked too early
    both.command.erase("prf_a")
    await settle()
    assert ring.rings == [] and both.stored() == []
    await both.close()


async def test_an_alarm_erased_during_its_last_window_is_not_reported_unanswered(
    tmp_path: Path,
) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring, timeout=5)  # one ring
    both.running.start("label of prf_a", 600, "fr", profile_id="prf_a")
    ring.on_first = lambda: both.command.erase("prf_a")
    await settle()
    assert ring.rings == ["label of prf_a"] and ring.unanswered == []
    await both.close()


async def test_a_busy_file_never_silences_a_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A missed alarm is worse than one more ring: a file locked by the command is read
    # as holding the timer.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("riz", 600, "fr")

    def locked(*_: object) -> bool:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(both.stores[0], "holds", locked)
    monkeypatch.setattr(both.stores[0], "ids", locked)
    monkeypatch.setattr(both.stores[0], "mark_rang", locked)
    assert [timer.label for timer in both.running.every()] == ["riz"]
    await settle()
    assert len(ring.rings) > 1  # it rang on
    await both.close()


def test_storing_the_first_ring_never_writes_back_an_erased_timer(tmp_path: Path) -> None:
    path = str(tmp_path / "timers.sqlite3")
    running, command = TimerStore(path), TimerStore(path)
    timer = Timer("label of prf_a", 600, "fr", profile_id="prf_a")
    running.save(timer)
    assert running.mark_rang(timer.id, 1.0) and running.all()[0].rang_at == 1.0
    assert running.ids() == {timer.id}
    command.delete(timer.id)
    assert not running.mark_rang(timer.id, 2.0) and not running.holds(timer.id)
    assert running.all() == [] and running.ids() == set()
    running.close()
    command.close()


async def test_a_failed_write_never_leaves_an_erased_timer_s_task_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Third review of PR 87: forgetting an erased timer writes nothing (its row is gone);
    # a failed delete there left its task running, which later dropped another member's
    # alarm at the same moment.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    at = fake.now + 3600
    both.running.set_alarm(at, "fr", profile_id="prf_a")
    both.command.erase("prf_a")

    def locked(*_: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(both.stores[0], "delete", locked)
    alarm, new = both.running.set_alarm(at, "fr", profile_id="prf_b")
    assert new and alarm.profile_id == "prf_b"
    monkeypatch.undo()
    await settle()
    assert ring.rings and set(ring.rings) == {alarm.label}
    await both.close()


async def test_a_cancelled_timer_never_rings_even_when_its_row_cannot_be_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("riz", 600, "fr")

    def locked(*_: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(both.stores[0], "delete", locked)
    assert both.running.cancel("riz") is not None  # cancelled; its row is retried
    await settle()
    assert ring.rings == [] and both.stored() == ["riz"]
    monkeypatch.undo()
    assert both.running.every() == [] and both.stored() == []  # retried at the next read
    await both.close()


async def test_an_alarm_two_members_asked_for_is_the_household_s(tmp_path: Path) -> None:
    # Third review of PR 87: the second member was told "already set" and nothing was
    # stored for them; erasing the first would have taken their alarm too.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    at = fake.now + 3600
    both.running.set_alarm(at, "fr", profile_id="prf_a")
    again, new = both.running.set_alarm(at, "fr", profile_id="prf_a")
    assert not new and again.profile_id == "prf_a"  # the same member: still theirs
    unknown, new = both.running.set_alarm(at, "fr")
    assert not new and unknown.profile_id == "prf_a"  # an unrecognised voice: still theirs
    shared, new = both.running.set_alarm(at, "fr", profile_id="prf_b")
    assert not new and shared.profile_id is None
    assert both.command.erase("prf_a") == 0
    await settle()
    assert ring.rings and set(ring.rings) == {shared.label}
    await both.close()


async def test_forgetting_an_erased_timer_never_forgets_the_one_now_under_its_name(
    tmp_path: Path,
) -> None:
    # Defence in depth: a stale check, for a timer replaced since, leaves its successor.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    old = both.running.start("riz", 600, "fr", profile_id="prf_a")
    new = both.running.start("riz", 900, "fr", profile_id="prf_b")  # replaces it
    assert both.running._erased(old)  # its row is gone
    assert both.running.every() == [new] and both.stored() == ["riz"]
    await both.close()


async def test_a_restart_whose_save_fails_keeps_the_timer_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fourth review of PR 87: the old timer was dropped before the new one was saved.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    old = both.running.start("riz", 600, "fr")

    def full(*_: object) -> None:
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(both.stores[0], "save", full)
    with pytest.raises(sqlite3.OperationalError):
        both.running.start("riz", 900, "fr")
    monkeypatch.undo()
    assert both.running.every() == [old] and both.stored() == ["riz"]
    await both.close()


async def test_an_alarm_erased_while_it_is_shared_is_set_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fourth review of PR 87: erased between the check and the sharing, it was "already set".
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    at = fake.now + 3600
    both.running.set_alarm(at, "fr", profile_id="prf_a")
    share = both.stores[0].share

    def erased_first(timer_id: str) -> bool:
        both.command.erase("prf_a")
        return share(timer_id)

    monkeypatch.setattr(both.stores[0], "share", erased_first)
    alarm, new = both.running.set_alarm(at, "fr", profile_id="prf_b")
    assert new and alarm.profile_id == "prf_b"
    assert both.running.every("alarm") == [alarm]
    await both.close()


async def test_restoring_twice_keeps_each_timer_s_row(tmp_path: Path) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("riz", 600, "fr")
    await both.running.restore()  # the same id, saved again: its row stays
    assert both.stored() == ["riz"] and [t.label for t in both.running.every()] == ["riz"]
    await settle()
    assert ring.rings
    await both.close()


async def test_a_restart_deletes_only_the_old_timer_s_row(tmp_path: Path) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("riz", 600, "fr")
    other = both.running.start("pâtes", 600, "fr")
    new = both.running.start("Riz", 900, "fr")  # the same key
    assert set(both.stores[0].ids()) == {new.id, other.id}
    await both.close()


async def test_a_restart_whose_old_row_cannot_be_deleted_still_runs_the_new_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fifth review of PR 87: the new row was saved, then a failed delete of the old one
    # left nothing running, and Jarvis said it failed.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    old = both.running.start("riz", 600, "fr")

    def locked(*_: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(both.stores[0], "delete", locked)
    new = both.running.start("riz", 900, "fr")
    assert both.stores[0].ids() == {old.id, new.id}  # the old row is left, for now
    monkeypatch.undo()
    assert both.running.every() == [new]
    assert both.stores[0].ids() == {new.id}  # Sixth review: retried at the next read
    await settle()
    assert ring.rings
    await both.close()


async def test_restoring_never_writes_back_a_row_erased_meanwhile(tmp_path: Path) -> None:
    # Fifth review of PR 87: restore reports a missed timer (an await) between rows; a
    # row erased then was written back by the next row's save.
    fake, ring = FakeTime(), RingSpy()
    path = tmp_path / "timers.sqlite3"
    seed = TimerStore(path)
    seed.save(Timer("brûlé", 60, "fr", ends_at=fake.now - 3600))  # missed: reported
    seed.save(Timer("label of prf_a", 600, "fr", ends_at=fake.now + 600, profile_id="prf_a"))
    seed.close()
    both = SideBySide(path, fake, ring)

    async def missed(timer: Timer) -> None:
        both.command.erase("prf_a")

    both.running._on_missed = missed
    await both.running.restore()
    assert both.stored() == []
    await settle()
    assert "label of prf_a" not in ring.rings
    await both.close()


async def test_restoring_never_reports_a_timer_erased_meanwhile(tmp_path: Path) -> None:
    # Sixth review of PR 87: a missed timer erased while another was reported was still
    # reported, its label sent for the erased person.
    fake, ring = FakeTime(), RingSpy()
    path = tmp_path / "timers.sqlite3"
    seed = TimerStore(path)
    seed.save(Timer("household", 60, "fr", ends_at=fake.now - 7200))
    seed.save(Timer("label of prf_a", 60, "fr", ends_at=fake.now - 3600, profile_id="prf_a"))
    seed.close()
    both = SideBySide(path, fake, ring)
    reported: list[str] = []

    async def missed(timer: Timer) -> None:
        reported.append(timer.label)
        both.command.erase("prf_a")

    both.running._on_missed = missed
    await both.running.restore()
    assert reported == ["household"] and both.stored() == []
    await both.close()


async def test_an_erasure_counts_only_the_rows_it_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review of PR 87: a row the running Jarvis deleted meanwhile (rang to its end) was
    # counted as erased.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("label of prf_a", 600, "fr", profile_id="prf_a")
    monkeypatch.setattr(both.stores[1], "delete", lambda timer_id: False)  # already gone
    assert both.command.erase("prf_a") == 0
    await both.close()


async def test_stopping_deletes_the_rows_a_locked_file_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review of PR 87: a row kept by a locked file is retried at the next read, and at
    # the stop, so that a cancelled timer does not come back at the next start.
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring)
    both.running.start("riz", 600, "fr")

    def locked(*_: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(both.stores[0], "delete", locked)
    both.running.cancel("riz")
    monkeypatch.undo()
    await both.close()  # no read in between
    assert both.stored() == []


async def test_a_timer_that_rang_to_its_end_has_its_kept_row_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, ring = FakeTime(), RingSpy()
    both = SideBySide(tmp_path / "timers.sqlite3", fake, ring, timeout=5)  # one ring
    both.running.start("riz", 600, "fr")
    delete = both.stores[0].delete
    failing = {"on": True}

    def locked_once(timer_id: str) -> bool:
        if failing.pop("on", False):
            raise sqlite3.OperationalError("database is locked")
        return delete(timer_id)

    monkeypatch.setattr(both.stores[0], "delete", locked_once)
    await settle()
    assert ring.rings == ["riz"] and ring.unanswered == ["riz"]
    assert both.stored() == ["riz"]  # kept by the lock
    assert both.running.every() == [] and both.stored() == []  # retried at the next read
    await both.close()
