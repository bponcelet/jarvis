"""Named timers that ring until "stop" (tickets P-05, M2-03).

A finished timer calls `on_ring` every `ring_interval_s` until it is stopped, or by
itself after `ring_timeout_s` when nobody answers.

Since M2-03 the timers live in the timers plugin's process (ADR 0018), and with a
`TimerStore` they survive a crash. At start, `restore()` brings them back:
- a timer still running goes on;
- one that was ringing rings again for the rest of its `ring_timeout_s`, then is
  dropped: the family heard it at least once;
- one that ended unheard less than `LATE_S` ago rings late, saying so;
- an older one is dropped, and `on_missed` reports it.

`clock` and `sleep` drive the whole timer, its rings included: tests run on a fake clock.

Labels are personal data: they are never logged.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

MAX_DURATION_S = 24 * 3600
LATE_S = 600.0  # a timer that ended during a crash still rings within 10 min (M2-03)


@dataclass(eq=False)
class Timer:
    label: str
    duration_s: float
    lang: str
    ends_at: float = 0.0  # seconds since the epoch: a crash does not stop the wall clock
    id: str = field(default_factory=lambda: f"timer_{uuid.uuid4().hex[:12]}")
    late: bool = False  # it ended while the plugin was down (M2-03)
    rang_at: float | None = None  # its first ring, seconds since the epoch

    @property
    def key(self) -> str:
        return timer_key(self.label)


RingCallback = Callable[[Timer], Awaitable[None]]


def _generic_labels(lang: str) -> list[str]:
    return [word.strip().casefold() for word in t("timer.generic_labels", lang).split("|")]


def timer_key(label: str) -> str:
    """How timers are told apart: case, spaces and hyphens aside, so that "micro-ondes"
    from the model and "micro ondes" from the fast path are one timer (M2-04)."""
    return " ".join(label.replace("-", " ").split()).casefold()


def timer_label(label: str, lang: str) -> str:
    """The label to keep. A generic word ("minuteur", "timer": the person gave no name)
    becomes the first word of the locale's list, so that a timer started as "timer" is
    found again as "minuteur"."""
    label = " ".join(label.split())
    generic = _generic_labels(lang)
    return generic[0] if label.casefold() in generic else label


def timer_message(
    key: str, label: str, lang: str, *, prefix: str = "timer"
) -> tuple[str, dict[str, str]]:
    """The message `timer.<key>` and its values, or `timer.<key>_unnamed` for a timer
    without a name: "C'est parti pour 10 secondes.", not "…, minuteur minuteur." """
    if is_unnamed(label, lang):
        return f"{prefix}.{key}_unnamed", {}
    return f"{prefix}.{key}", {"name": label}


def is_unnamed(label: str, lang: str) -> bool:
    """Whether `label` is a word for "timer": the person gave the timer no name."""
    return " ".join(label.split()).casefold() in _generic_labels(lang)


def timer_speech(key: str, label: str, lang: str, **values: str) -> str:
    message, named = timer_message(key, label, lang)
    return t(message, lang, **named, **values)


def spoken_duration(seconds: int, lang: str) -> str:
    """ "une minute et 30 secondes": hours and minutes, or minutes and seconds."""
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        units = [(hours, "hour"), (minutes, "minute")]
    else:
        units = [(minutes, "minute"), (secs, "second")]
    parts = [
        t(f"duration.one_{unit}", lang) if count == 1 else t(f"duration.{unit}s", lang, n=count)
        for count, unit in units
        if count
    ]
    if len(parts) == 2:
        return t("duration.and", lang, first=parts[0], second=parts[1])
    return parts[0]


class TimerStore:
    """Running timers in SQLite, in the plugin's own folder (ADR 0018); ":memory:" for
    tests. Each change is committed at once."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        try:
            self._create()
        except BaseException:
            self._db.close()  # a damaged file must not stay open (Windows cannot move it)
            raise

    def _create(self) -> None:
        # Erased labels are overwritten, not left in free pages (spec, section 6).
        self._db.execute("PRAGMA secure_delete = ON")
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS timer (id TEXT PRIMARY KEY, label TEXT NOT NULL, "
                "lang TEXT NOT NULL, duration_s REAL NOT NULL, ends_at REAL NOT NULL, "
                "rang_at REAL)"
            )
            columns = {row[1] for row in self._db.execute("PRAGMA table_info(timer)")}
            if "rang_at" not in columns:  # a file from before the first ring was stored
                self._db.execute("ALTER TABLE timer ADD COLUMN rang_at REAL")

    def save(self, timer: Timer) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO timer (id, label, lang, duration_s, ends_at, rang_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (timer.id, timer.label, timer.lang, timer.duration_s, timer.ends_at, timer.rang_at),
            )

    def delete(self, timer_id: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM timer WHERE id = ?", (timer_id,))

    def clear(self) -> None:
        with self._db:
            self._db.execute("DELETE FROM timer")

    def all(self) -> list[Timer]:
        rows = self._db.execute(
            "SELECT id, label, lang, duration_s, ends_at, rang_at FROM timer ORDER BY ends_at"
        ).fetchall()
        return [
            Timer(label, duration_s, lang, ends_at=ends_at, id=timer_id, rang_at=rang_at)
            for timer_id, label, lang, duration_s, ends_at, rang_at in rows
        ]

    def close(self) -> None:
        self._db.close()


class Timers:
    def __init__(
        self,
        on_ring: RingCallback,
        *,
        ring_interval_s: float,
        ring_timeout_s: float,
        store: TimerStore | None = None,
        on_missed: RingCallback | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._on_ring = on_ring
        self._on_missed = on_missed
        self._interval = ring_interval_s
        self._timeout = ring_timeout_s
        self._store = store
        self._clock = clock
        self._sleep = sleep
        self._tasks: dict[str, tuple[Timer, asyncio.Task[None]]] = {}
        self._ringing: dict[str, Timer] = {}

    def start(self, label: str, duration_s: float, lang: str) -> Timer:
        """Start (or restart) the timer `label`. Raises `ValueError` for a bad duration."""
        label = " ".join(label.split())
        if not label:
            raise ValueError("a timer needs a label")
        if not 0 < duration_s <= MAX_DURATION_S:
            raise ValueError(f"a timer lasts between 1 s and 24 h, not {duration_s} s")
        timer = Timer(label, duration_s, lang, ends_at=self._clock() + duration_s)
        self._schedule(timer)
        log.info("timer started for %.0f s", duration_s, extra={"duration_s": duration_s})
        return timer

    async def restore(self) -> None:
        """Bring back the stored timers after a restart (M2-03)."""
        if self._store is None:
            return
        now = self._clock()
        for timer in self._store.all():
            if timer.rang_at is not None:
                if now < timer.rang_at + self._timeout:
                    self._schedule(timer)  # it was ringing: the rest of its ring window
                else:
                    self._store.delete(timer.id)  # heard, and rang to its end
                continue
            if timer.ends_at > now - LATE_S:
                timer.late = timer.ends_at <= now
                self._schedule(timer)
                continue
            self._store.delete(timer.id)
            log.info("timer missed during a stop of %.0f s", now - timer.ends_at)
            if self._on_missed is not None:
                try:
                    await self._on_missed(timer)
                except Exception as exc:
                    log.warning("missed timer not reported (%s)", type(exc).__name__)

    def cancel(self, label: str) -> Timer | None:
        """Cancel the timer `label` (running or ringing); None if there is none."""
        key = timer_key(label)
        timer = self._tasks.get(key, (None, None))[0]
        self._drop(key)
        return timer

    def active(self) -> list[tuple[Timer, float]]:
        """Running timers (not ringing) with their remaining seconds, soonest first."""
        now = self._clock()
        running = [
            (timer, max(0.0, timer.ends_at - now))
            for key, (timer, _) in self._tasks.items()
            if key not in self._ringing
        ]
        return sorted(running, key=lambda item: item[1])

    def ringing(self) -> list[Timer]:
        return list(self._ringing.values())

    def every(self) -> list[Timer]:
        """Every timer, running or ringing, soonest first."""
        return sorted((timer for timer, _ in self._tasks.values()), key=lambda t: t.ends_at)

    def clear(self) -> list[Timer]:
        """Cancel every timer and forget it (erasure); returns them."""
        cleared = self.every()
        for timer in cleared:
            self._drop(timer.key)
        if self._store is not None:
            self._store.clear()  # whatever the file holds, not only what is running
        return cleared

    def stop_ringing(self, ids: set[str] | None = None) -> list[Timer]:
        """Stop the ringing timers ("stop"), or only those of `ids`; returns them."""
        stopped = [t for t in self._ringing.values() if ids is None or t.id in ids]
        for timer in stopped:
            self._drop(timer.key)
        return stopped

    async def close(self) -> None:
        """Stop the tasks; stored timers stay stored, for the next start."""
        tasks = [task for _, task in self._tasks.values()]
        self._tasks.clear()
        self._ringing.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _schedule(self, timer: Timer) -> None:
        self._drop(timer.key)
        task = asyncio.get_running_loop().create_task(self._run(timer))
        self._tasks[timer.key] = (timer, task)
        if self._store is not None:
            self._store.save(timer)

    def _drop(self, key: str) -> None:
        self._ringing.pop(key, None)
        timer, task = self._tasks.pop(key, (None, None))
        if timer is not None and self._store is not None:
            self._store.delete(timer.id)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _run(self, timer: Timer) -> None:
        finished = False
        try:
            await self._sleep(max(0.0, timer.ends_at - self._clock()))
            self._ringing[timer.key] = timer
            if timer.rang_at is None:
                timer.rang_at = self._clock()
                if self._store is not None:
                    self._store.save(timer)  # a restart does not say "late" for a heard ring
            # On the wall clock, as `ends_at`: it survives a restart. A clock set back
            # makes a ring last longer, never shorter.
            deadline = timer.rang_at + self._timeout
            while True:
                try:
                    await self._on_ring(timer)
                except Exception as exc:
                    log.warning("timer ring failed (%s)", type(exc).__name__)
                if self._ringing.get(timer.key) is not timer:
                    return  # stopped or cancelled during its ring
                if self._clock() + self._interval > deadline:
                    log.info("timer stopped ringing: nobody answered")
                    break
                await self._sleep(self._interval)
            finished = True
        finally:
            current = self._tasks.get(timer.key)
            if current is not None and current[0] is timer:
                self._tasks.pop(timer.key, None)
                self._ringing.pop(timer.key, None)
                # Rang to the end: forgotten. Cancelled by close() (Jarvis stopping, or a
                # crash): kept for the next start.
                if finished and self._store is not None:
                    self._store.delete(timer.id)
