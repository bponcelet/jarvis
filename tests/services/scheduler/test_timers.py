"""Named timers that ring until "stop" (ticket P-05). Short real durations, no audio."""

from __future__ import annotations

import asyncio

import pytest

from jarvis.services.scheduler.timers import Timer, Timers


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
