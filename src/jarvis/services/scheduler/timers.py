"""Named timers that ring until "stop" (ticket P-05).

A finished timer calls `on_ring` every `ring_interval_s` until `stop_ringing()`, or by
itself after `ring_timeout_s` when nobody answers. Timers live in memory: a restart
loses them, and an interrupted timer is never replayed (technical spec, section 7).
Labels are personal data: they are never logged.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

MAX_DURATION_S = 24 * 3600


@dataclass(eq=False)
class Timer:
    label: str
    duration_s: float
    lang: str
    started: float = field(default_factory=time.monotonic)

    @property
    def key(self) -> str:
        return self.label.casefold()


RingCallback = Callable[[Timer], Awaitable[None]]


def _generic_labels(lang: str) -> list[str]:
    return [word.strip().casefold() for word in t("timer.generic_labels", lang).split("|")]


def timer_label(label: str, lang: str) -> str:
    """The label to keep. A generic word ("minuteur", "timer": the person gave no name)
    becomes the first word of the locale's list, so that a timer started as "timer" is
    found again as "minuteur"."""
    label = " ".join(label.split())
    generic = _generic_labels(lang)
    return generic[0] if label.casefold() in generic else label


def timer_speech(key: str, label: str, lang: str, **values: str) -> str:
    """`timer.<key>` naming the timer, or `timer.<key>_unnamed` for a timer without a
    name: "C'est parti pour 10 secondes.", not "…, minuteur minuteur." """
    if " ".join(label.split()).casefold() in _generic_labels(lang):
        return t(f"timer.{key}_unnamed", lang, **values)
    return t(f"timer.{key}", lang, name=label, **values)


class Timers:
    def __init__(
        self, on_ring: RingCallback, *, ring_interval_s: float, ring_timeout_s: float
    ) -> None:
        self._on_ring = on_ring
        self._interval = ring_interval_s
        self._timeout = ring_timeout_s
        self._tasks: dict[str, tuple[Timer, asyncio.Task[None]]] = {}
        self._ringing: dict[str, Timer] = {}

    def start(self, label: str, duration_s: float, lang: str) -> Timer:
        """Start (or restart) the timer `label`. Raises `ValueError` for a bad duration."""
        label = " ".join(label.split())
        if not label:
            raise ValueError("a timer needs a label")
        if not 0 < duration_s <= MAX_DURATION_S:
            raise ValueError(f"a timer lasts between 1 s and 24 h, not {duration_s} s")
        timer = Timer(label, duration_s, lang)
        self._drop(timer.key)
        task = asyncio.get_running_loop().create_task(self._run(timer))
        self._tasks[timer.key] = (timer, task)
        log.info("timer started for %.0f s", duration_s, extra={"duration_s": duration_s})
        return timer

    def cancel(self, label: str) -> Timer | None:
        """Cancel the timer `label` (running or ringing); None if there is none."""
        key = " ".join(label.split()).casefold()
        timer = self._tasks.get(key, (None, None))[0]
        self._drop(key)
        return timer

    def active(self) -> list[tuple[Timer, float]]:
        """Running timers (not ringing) with their remaining seconds, soonest first."""
        now = time.monotonic()
        running = [
            (timer, max(0.0, timer.started + timer.duration_s - now))
            for key, (timer, _) in self._tasks.items()
            if key not in self._ringing
        ]
        return sorted(running, key=lambda item: item[1])

    def ringing(self) -> list[Timer]:
        return list(self._ringing.values())

    def stop_ringing(self) -> list[Timer]:
        """Stop every ringing timer ("stop"); returns them."""
        stopped = list(self._ringing.values())
        for timer in stopped:
            self._drop(timer.key)
        return stopped

    async def close(self) -> None:
        tasks = [task for _, task in self._tasks.values()]
        self._tasks.clear()
        self._ringing.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _drop(self, key: str) -> None:
        self._ringing.pop(key, None)
        _, task = self._tasks.pop(key, (None, None))
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _run(self, timer: Timer) -> None:
        try:
            await asyncio.sleep(timer.duration_s)
            self._ringing[timer.key] = timer
            deadline = time.monotonic() + self._timeout
            while True:
                try:
                    await self._on_ring(timer)
                except Exception as exc:
                    log.warning("timer ring failed (%s)", type(exc).__name__)
                if time.monotonic() + self._interval > deadline:
                    log.info("timer stopped ringing: nobody answered")
                    break
                await asyncio.sleep(self._interval)
        finally:
            current = self._tasks.get(timer.key)
            if current is not None and current[0] is timer:
                self._tasks.pop(timer.key, None)
                self._ringing.pop(timer.key, None)
