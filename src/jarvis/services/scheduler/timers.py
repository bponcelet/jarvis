"""Named timers, and alarms, that ring until "stop" (tickets P-05, M2-03, M2-06).

A finished timer calls `on_ring` every `ring_interval_s` until it is stopped, or by
itself after `ring_timeout_s` when nobody answers. One more interval is left to answer
the last ring; then `on_unanswered` is called (an alarm is told later, M2-06).

Since M2-03 the timers live in the timers plugin's process (ADR 0018), and with a
`TimerStore` they survive a crash. At start, `restore()` brings them back:
- a timer still running goes on;
- one that was ringing rings again for the rest of its `ring_timeout_s`, then is
  dropped: the family heard it at least once. Past its window, `on_unanswered` reports
  it: rows of stopped timers are deleted, so nobody answered it;
- one that ended unheard less than `LATE_S` ago rings late, saying so;
- an older one is dropped, and `on_missed` reports it.

`clock` and `sleep` drive the whole timer, its rings included: tests run on a fake clock.

An alarm (M2-06) is a timer that ends at a given moment, kind "alarm": the same rings,
"stop", storage and restart rules (late within 10 minutes, else missed). Timers and
alarms keep who set them (`profile_id`) and where (`device_id`), for the rights of each
person once voices are recognised (M3) and for the device that rings.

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
_RECHECK_S = 60.0  # how often a far timer rechecks the wall clock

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
    kind: str = "timer"  # or "alarm" (M2-06), "reminder" (M2-07: the label is its text)
    profile_id: str | None = None  # who set it; None until voices are recognised (M3)
    device_id: str | None = None  # where it was set, and rings

    @property
    def key(self) -> str:
        # An alarm is its moment: two alarms at 7:00 tomorrow are one. A reminder is its
        # moment and its text.
        if self.kind == "timer":
            return timer_key(self.label)
        if self.kind == "reminder":
            return f"reminder:{round(self.ends_at)}:{timer_key(self.label)}"
        return f"{self.kind}:{self.label}"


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


_ADDED_COLUMNS = (
    ("rang_at", "REAL"),
    ("kind", "TEXT NOT NULL DEFAULT 'timer'"),
    ("profile_id", "TEXT"),
    ("device_id", "TEXT"),
)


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
                "rang_at REAL, kind TEXT NOT NULL DEFAULT 'timer', profile_id TEXT, "
                "device_id TEXT)"
            )
            columns = {row[1] for row in self._db.execute("PRAGMA table_info(timer)")}
            # A file from before the first ring was stored (M2-03), or before alarms.
            for column, kind in _ADDED_COLUMNS:
                if column not in columns:
                    self._db.execute(f"ALTER TABLE timer ADD COLUMN {column} {kind}")

    def save(self, timer: Timer) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO timer (id, label, lang, duration_s, ends_at, rang_at, "
                "kind, profile_id, device_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    timer.id,
                    timer.label,
                    timer.lang,
                    timer.duration_s,
                    timer.ends_at,
                    timer.rang_at,
                    timer.kind,
                    timer.profile_id,
                    timer.device_id,
                ),
            )

    def delete(self, timer_id: str) -> bool:
        """Delete a row; False if it was already gone (erased)."""
        with self._db:
            cursor = self._db.execute("DELETE FROM timer WHERE id = ?", (timer_id,))
        return cursor.rowcount > 0

    def mark_rang(self, timer_id: str, rang_at: float) -> bool:
        """Store a timer's first ring; False if its row is gone. An update, never an
        insert: a timer erased beside the running Jarvis is not written back (M3-06)."""
        with self._db:
            cursor = self._db.execute(
                "UPDATE timer SET rang_at = ? WHERE id = ?", (rang_at, timer_id)
            )
        return cursor.rowcount > 0

    def holds(self, timer_id: str) -> bool:
        """Whether the file still holds `timer_id`: a data command may erase it (M3-06)."""
        row = self._db.execute("SELECT 1 FROM timer WHERE id = ?", (timer_id,)).fetchone()
        return row is not None

    def share(self, timer_id: str) -> bool:
        """Make a timer the household's: asked for by two members (M3-06). False if its
        row is gone (erased)."""
        with self._db:
            cursor = self._db.execute(
                "UPDATE timer SET profile_id = NULL WHERE id = ?", (timer_id,)
            )
        return cursor.rowcount > 0

    def ids(self) -> set[str]:
        """The ids the file holds."""
        return {row[0] for row in self._db.execute("SELECT id FROM timer")}

    def all(self) -> list[Timer]:
        rows = self._db.execute(
            "SELECT id, label, lang, duration_s, ends_at, rang_at, kind, profile_id, device_id "
            "FROM timer ORDER BY ends_at"
        ).fetchall()
        return [
            Timer(
                row[1],
                row[3],
                row[2],
                ends_at=row[4],
                id=row[0],
                rang_at=row[5],
                kind=row[6],
                profile_id=row[7],
                device_id=row[8],
            )
            for row in rows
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
        on_unanswered: RingCallback | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._on_ring = on_ring
        self._on_missed = on_missed
        self._on_unanswered = on_unanswered  # rang to its timeout, nobody said "stop"
        self._interval = ring_interval_s
        self._timeout = ring_timeout_s
        self._store = store
        self._clock = clock
        self._sleep = sleep
        self._tasks: dict[str, tuple[Timer, asyncio.Task[None]]] = {}
        self._ringing: dict[str, Timer] = {}
        self._stale: set[str] = set()  # rows of dropped timers a locked file kept

    def start(
        self,
        label: str,
        duration_s: float,
        lang: str,
        *,
        profile_id: str | None = None,
        device_id: str | None = None,
    ) -> Timer:
        """Start (or restart) the timer `label`. Raises `ValueError` for a bad duration."""
        label = " ".join(label.split())
        if not label:
            raise ValueError("a timer needs a label")
        if not 0 < duration_s <= MAX_DURATION_S:
            raise ValueError(f"a timer lasts between 1 s and 24 h, not {duration_s} s")
        timer = Timer(
            label,
            duration_s,
            lang,
            ends_at=self._clock() + duration_s,
            profile_id=profile_id,
            device_id=device_id,
        )
        self._schedule(timer)
        log.info("timer started for %.0f s", duration_s, extra={"duration_s": duration_s})
        return timer

    def set_alarm(
        self,
        at: float,
        lang: str,
        *,
        profile_id: str | None = None,
        device_id: str | None = None,
    ) -> tuple[Timer, bool]:
        """An alarm at `at` (seconds since the epoch), and whether it is new: one already
        set for that moment stays as it is. Raises `ValueError` for a moment past."""
        label = str(round(at))
        return self.set_at(at, lang, "alarm", label, profile_id=profile_id, device_id=device_id)

    def set_at(
        self,
        at: float,
        lang: str,
        kind: str,
        label: str,
        *,
        profile_id: str | None = None,
        device_id: str | None = None,
    ) -> tuple[Timer, bool]:
        """A timer of `kind` ending at `at` (an alarm, a reminder), and whether it is new:
        one with the same key stays as it is. Raises `ValueError` for a moment past."""
        now = self._clock()
        if at <= now:
            raise ValueError(f"a {kind} must ring in the future")
        timer = Timer(
            label,
            at - now,
            lang,
            ends_at=at,
            kind=kind,
            profile_id=profile_id,
            device_id=device_id,
        )
        self._prune()
        existing = self._tasks.get(timer.key)
        if existing is not None:
            held = existing[0]
            if profile_id is None or held.profile_id in (None, profile_id):
                return held, False
            # Asked for by another recognised member: the household's, so that erasing
            # one of them does not take it from the other (M3-06).
            if self._store is None or self._store.share(held.id):
                held.profile_id = None
                return held, False
            self._forget(held)  # erased meanwhile: set anew
        self._schedule(timer)
        log.info("%s set in %.0f s", kind, at - now)
        return timer, True

    async def restore(self) -> None:
        """Bring back the stored timers after a restart (M2-03)."""
        if self._store is None:
            return
        now = self._clock()
        for timer in self._store.all():
            if timer.rang_at is not None:
                if now < timer.rang_at + self._timeout:
                    self._schedule(timer, save=False)  # ringing: the rest of its window
                # Rang to its end, and nobody stopped it; erased meanwhile: not reported.
                elif self._store.delete(timer.id):
                    await _report(self._on_unanswered, timer, "unanswered")
                continue
            if timer.ends_at > now - LATE_S:
                timer.late = timer.ends_at <= now
                self._schedule(timer, save=False)
                continue
            if self._store.delete(timer.id):  # erased meanwhile: not reported
                log.info("timer missed during a stop of %.0f s", now - timer.ends_at)
                await _report(self._on_missed, timer, "missed")

    def cancel(self, label: str) -> Timer | None:
        """Cancel the timer `label` (running or ringing); None if there is none."""
        self._prune()
        key = timer_key(label)
        timer = self._tasks.get(key, (None, None))[0]
        self._drop(key)
        return timer

    def cancel_alarm(self, alarm: Timer) -> None:
        self._drop(alarm.key)

    def active(self, kind: str = "timer") -> list[tuple[Timer, float]]:
        """Running timers (not ringing) of `kind` with their remaining seconds, soonest
        first."""
        self._prune()
        now = self._clock()
        running = [
            (timer, max(0.0, timer.ends_at - now))
            for key, (timer, _) in self._tasks.items()
            if key not in self._ringing and timer.kind == kind
        ]
        return sorted(running, key=lambda item: item[1])

    def ringing(self, kind: str | None = "timer") -> list[Timer]:
        """The timers of `kind` ringing; every one with None."""
        self._prune()
        return [t for t in self._ringing.values() if kind is None or t.kind == kind]

    def every(self, kind: str | None = "timer") -> list[Timer]:
        """Every timer of `kind` (every one with None), running or ringing, soonest first."""
        self._prune()
        return sorted(
            (t for t, _ in self._tasks.values() if kind is None or t.kind == kind),
            key=lambda t: t.ends_at,
        )

    def owned_by(self, profile_id: str) -> list[Timer]:
        """The timers and alarms of `profile_id`, and those without an owner: the
        household's, which a member's export shows too (M3-06)."""
        return [t for t in self.every(None) if t.profile_id in (profile_id, None)]

    def stored_for(self, profile_id: str) -> list[Timer]:
        """`owned_by` read from the stored file, for an export (M3-01): a data command's
        plugin restores nothing (`data_only`), so only the file knows its timers. The
        running Jarvis keeps the file and its timers in step. Without a file: `owned_by`."""
        if self._store is None:
            return self.owned_by(profile_id)
        return [t for t in self._store.all() if t.profile_id in (profile_id, None)]

    def erase(self, profile_id: str, kind: str | None = None) -> int:
        """Erasure (M3-06): cancel and forget the timers of `profile_id`, of `kind` (every
        kind with None), running or only stored: a data command restores nothing, so
        the file is read too. Those without an owner are the household's and stay.
        Returns how many were erased."""

        def mine(timer: Timer) -> bool:
            return timer.profile_id == profile_id and kind in (None, timer.kind)

        running = [timer for timer in self.every(None) if mine(timer)]
        for timer in running:
            self._drop(timer.key)
        erased = {timer.id for timer in running}
        if self._store is not None:
            for timer in self._store.all():
                # Counted only if deleted here: not if the running Jarvis deleted it meanwhile.
                if mine(timer) and self._store.delete(timer.id):
                    erased.add(timer.id)
        return len(erased)

    def stop_ringing(self, ids: set[str] | None = None) -> list[Timer]:
        """Stop the ringing timers ("stop"), or only those of `ids`; returns them."""
        self._prune()
        stopped = [t for t in self._ringing.values() if ids is None or t.id in ids]
        for timer in stopped:
            self._drop(timer.key)
        return stopped

    async def close(self) -> None:
        """Stop the tasks; stored timers stay stored, for the next start. The rows of
        dropped timers a locked file kept are tried once more, so that they do not come
        back at the next start."""
        self._retry_stale()
        tasks = [task for _, task in self._tasks.values()]
        self._tasks.clear()
        self._ringing.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _schedule(self, timer: Timer, *, save: bool = True) -> None:
        """Run `timer`, replacing the one with its key. `save=False` for a restored row,
        already in the file: saving it again could write back a row erased meanwhile."""
        if save and self._store is not None:
            self._store.save(timer)  # first: a failed save changes nothing
        replaced = self._tasks.get(timer.key)
        if replaced is not None and replaced[0].id == timer.id:
            self._forget(replaced[0])  # the same row: kept
        else:
            self._drop(timer.key)
        task = asyncio.get_running_loop().create_task(self._run(timer))
        self._tasks[timer.key] = (timer, task)

    def _drop(self, key: str) -> None:
        self._ringing.pop(key, None)
        timer, task = self._tasks.pop(key, (None, None))
        if task is not None and task is not asyncio.current_task():
            task.cancel()  # before the delete: a failed delete does not leave it ringing
        if timer is not None:
            self._delete_row(timer.id)

    def _delete_row(self, timer_id: str) -> None:
        """Delete a dropped timer's row; a locked file keeps it until the next read
        retries (`_prune`), so that it does not come back at the next start."""
        if self._store is None:
            return
        try:
            self._store.delete(timer_id)
        except sqlite3.Error as exc:
            log.warning("timer row not deleted, retried later (%s)", type(exc).__name__)
            self._stale.add(timer_id)

    def _forget(self, timer: Timer) -> None:
        """Forget `timer`, whose row is already gone: no write. Only this very timer,
        never another one that now holds its key."""
        current = self._tasks.get(timer.key)
        if current is None or current[0] is not timer:
            return
        del self._tasks[timer.key]
        self._ringing.pop(timer.key, None)
        if current[1] is not asyncio.current_task():
            current[1].cancel()

    def _prune(self) -> None:
        """Forget the timers a data command erased from the file beside this running
        Jarvis (M3-06), before they are read: every timer here has its row (saved when
        scheduled, deleted when dropped), unless it was erased from outside."""
        if self._store is None:
            return
        self._retry_stale()
        if not self._tasks:
            return
        try:
            stored = self._store.ids()
        except sqlite3.Error as exc:
            log.warning("timers file not read (%s)", type(exc).__name__)
            return  # kept: a missed alarm is worse than a forgotten erasure
        for timer, _ in list(self._tasks.values()):
            if timer.id not in stored:
                log.info("timer forgotten: erased from its file")
                self._forget(timer)

    def _retry_stale(self) -> None:
        """Delete the rows of dropped timers a locked file kept (`_delete_row`)."""
        if self._store is None:
            return
        for timer_id in list(self._stale):
            try:
                self._store.delete(timer_id)
            except sqlite3.Error:
                return  # still locked: at the next read
            self._stale.discard(timer_id)

    def _erased(self, timer: Timer) -> bool:
        """Whether a data command erased `timer` from the file beside this running Jarvis
        (M3-06); then it is forgotten here too, without a ring or a report."""
        if self._store is None:
            return False
        try:
            if self._store.holds(timer.id):
                return False
        except sqlite3.Error as exc:
            log.warning("timers file not read (%s)", type(exc).__name__)
            return False  # rings on: a missed alarm is worse than one more ring
        log.info("timer forgotten: erased from its file")
        self._forget(timer)
        return True

    def _mark_rang(self, timer: Timer) -> bool:
        """Store the first ring, so that a restart does not say "late" for a heard ring;
        False if a data command erased the timer. A file that cannot be written keeps
        the timer ringing: a missed alarm is worse."""
        if self._store is None or timer.rang_at is None:
            return True
        try:
            return self._store.mark_rang(timer.id, timer.rang_at)
        except sqlite3.Error as exc:
            log.warning("timer ring not stored (%s)", type(exc).__name__)
            return True

    async def _run(self, timer: Timer) -> None:
        finished = False
        try:
            # By the minute, then the rest: an alarm days ahead follows the wall clock when
            # it is corrected (NTP at boot, a suspended machine), not the one it was set on.
            while (left := timer.ends_at - self._clock()) > _RECHECK_S:
                await self._sleep(_RECHECK_S)
            await self._sleep(max(0.0, left))
            if self._erased(timer):
                return
            self._ringing[timer.key] = timer
            resumed = timer.rang_at is not None  # it was ringing before a restart
            if timer.rang_at is None:
                timer.rang_at = self._clock()
                if not self._mark_rang(timer):
                    self._forget(timer)  # erased between the check and the ring
                    return
            # On the wall clock, as `ends_at`: it survives a restart. A clock set back
            # makes a ring last longer, never shorter.
            deadline = timer.rang_at + self._timeout
            if resumed:
                # The rings resume on their beat: a reminder told twice before a crash is
                # not told a third time at the restart (review of M2-07).
                since = self._clock() - timer.rang_at
                wait = -since % self._interval
                await self._sleep(wait)  # the next beat, or the end of the last one's grace
                if self._ringing.get(timer.key) is not timer:
                    return
                if self._clock() > deadline:
                    if self._erased(timer):
                        return
                    log.info("timer stopped ringing: nobody answered")
                    await _report(self._on_unanswered, timer, "unanswered")
                    finished = True
                    return
            while True:
                if self._erased(timer):
                    return
                try:
                    await self._on_ring(timer)
                except Exception as exc:
                    log.warning("timer ring failed (%s)", type(exc).__name__)
                if self._ringing.get(timer.key) is not timer:
                    return  # stopped or cancelled during its ring
                if self._clock() + self._interval > deadline:
                    await self._sleep(self._interval)  # time to answer the last ring
                    if self._ringing.get(timer.key) is not timer or self._erased(timer):
                        return  # stopped (or erased) after its last ring
                    log.info("timer stopped ringing: nobody answered")
                    await _report(self._on_unanswered, timer, "unanswered")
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
                if finished:
                    self._delete_row(timer.id)


async def _report(callback: RingCallback | None, timer: Timer, what: str) -> None:
    """Call `on_missed` or `on_unanswered`; a failure never stops the timers."""
    if callback is None:
        return
    try:
        await callback(timer)
    except Exception as exc:
        log.warning("%s timer not reported (%s)", what, type(exc).__name__)


def open_store(folder: Path, name: str = "timers.sqlite3") -> TimerStore:
    """A timers plugin's file (the timers', the reminders'). A damaged one is deleted, so that
    the timers still work; its timers are lost, and no copy of their labels is left
    behind."""
    path = folder / name
    try:
        store = TimerStore(path)
    except sqlite3.DatabaseError as exc:
        _damaged(path, exc)
        return TimerStore(path)
    try:
        store.all()
    except sqlite3.DatabaseError as exc:
        store.close()
        _damaged(path, exc)
        return TimerStore(path)
    return store


# Errors that pass: the file is busy or out of reach, not damaged. The plugin fails to
# start and is tried again at its restart, the file kept.
TRANSIENT = ("SQLITE_BUSY", "SQLITE_LOCKED", "SQLITE_CANTOPEN", "SQLITE_IOERR", "SQLITE_FULL")


def _damaged(path: Path, exc: sqlite3.DatabaseError) -> None:
    name = getattr(exc, "sqlite_errorname", "") or ""
    if name.startswith(TRANSIENT):
        raise exc
    for leftover in (
        path,
        path.with_name(path.name + "-journal"),
        path.with_name(path.name + "-wal"),
    ):
        leftover.unlink(missing_ok=True)
    log.warning("timers file damaged (%s): deleted, starting empty", type(exc).__name__)
