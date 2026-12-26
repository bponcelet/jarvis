"""Named timers that ring until "stop" (ticket P-05). Short real durations, no audio."""

from __future__ import annotations

import asyncio
import itertools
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
# same file, and the running one must not bring an erased timer back (review of PR 87).


def side_by_side(fake: FakeTime, path: object, ring: RingSpy) -> tuple[Timers, Timers]:
    running = Timers(
        ring,
        ring_interval_s=10,
        ring_timeout_s=300,
        store=TimerStore(str(path)),
        clock=fake,
        sleep=fake.sleep,
    )
    command = Timers(ring, ring_interval_s=10, ring_timeout_s=300, store=TimerStore(str(path)))
    return running, command


class RingSpy:
    def __init__(self) -> None:
        self.rings: list[str] = []
        self.on_first: Callable[[], object] | None = None

    async def __call__(self, timer: Timer) -> None:
        self.rings.append(timer.label)
        if len(self.rings) == 1 and self.on_first is not None:
            self.on_first()


async def test_a_timer_erased_beside_the_running_jarvis_neither_rings_nor_comes_back(
    tmp_path: Path,
) -> None:
    path, fake, ring = tmp_path / "timers.sqlite3", FakeTime(), RingSpy()
    running, command = side_by_side(fake, path, ring)
    running.start("Camille's secret", 600, "fr", profile_id="prf_a")
    running.start("household", 600, "fr")
    assert command.erase("prf_a") == 1
    await settle()
    assert ring.rings[0] == "household" and "Camille's secret" not in ring.rings
    await running.close()
    assert [t.label for t in TimerStore(str(path)).all()] == []  # household rang out


async def test_a_ringing_timer_erased_beside_the_running_jarvis_stops_and_stays_gone(
    tmp_path: Path,
) -> None:
    path, fake, ring = tmp_path / "timers.sqlite3", FakeTime(), RingSpy()
    running, command = side_by_side(fake, path, ring)
    running.start("Camille's secret", 600, "fr", profile_id="prf_a")
    ring.on_first = lambda: command.erase("prf_a")
    await settle()
    assert ring.rings == ["Camille's secret"]  # erased during its first ring: no other
    assert running.ringing() == [] and running.active() == []
    await running.close()
    assert TimerStore(str(path)).all() == []


def test_storing_the_first_ring_never_writes_back_an_erased_timer(tmp_path: Path) -> None:
    path = str(tmp_path / "timers.sqlite3")
    running, command = TimerStore(path), TimerStore(path)
    timer = Timer("Camille's secret", 600, "fr", profile_id="prf_a")
    running.save(timer)
    assert running.mark_rang(timer.id, 1.0) and running.all()[0].rang_at == 1.0
    command.delete(timer.id)
    assert not running.mark_rang(timer.id, 2.0) and not running.holds(timer.id)
    assert running.all() == []
