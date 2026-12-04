"""Push-to-talk key (ticket P-01).

`PynputKeyListener` installs a global keyboard hook so the key works whatever
window has the focus. The hook sees every key typed on the machine, so the
filter drops every other key at once: it is never stored, logged or forwarded.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from jarvis.satellite.devices import AudioSupportMissingError

Handler = Callable[[], None]


class KeyListener(Protocol):
    """Calls `on_down` / `on_up` (from any thread) when the push-to-talk key moves."""

    def start(self, on_down: Handler, on_up: Handler) -> None: ...

    def stop(self) -> None: ...


def key_name(key: object) -> str | None:
    """pynput name of a key: `ctrl_r` for special keys, the lowercase character otherwise."""
    name = getattr(key, "name", None)
    if isinstance(name, str):
        return name
    char = getattr(key, "char", None)
    return char.lower() if isinstance(char, str) else None


def key_filter(
    target: str, *, on_down: Handler, on_up: Handler
) -> tuple[Callable[[Any], None], Callable[[Any], None]]:
    """pynput press/release handlers that only react to `target`."""

    def on_press(key: Any) -> None:
        if key_name(key) == target:
            on_down()

    def on_release(key: Any) -> None:
        if key_name(key) == target:
            on_up()

    return on_press, on_release


class PynputKeyListener:
    def __init__(self, key: str) -> None:
        self.key = key
        self._listener: Any = None

    def start(self, on_down: Handler, on_up: Handler) -> None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise AudioSupportMissingError(
                f"push-to-talk needs pynput: run `uv sync --extra voice` ({exc})"
            ) from None
        if len(self.key) > 1 and not hasattr(keyboard.Key, self.key):
            raise ValueError(
                f"audio.push_to_talk_key: {self.key!r} is not a pynput key name "
                "(examples: ctrl_r, alt_gr, f8, scroll_lock) or a single character"
            )
        on_press, on_release = key_filter(self.key, on_down=on_down, on_up=on_up)
        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
