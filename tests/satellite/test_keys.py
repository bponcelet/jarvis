"""Push-to-talk key filtering (ticket P-01).

The keyboard hook sees every key typed on the laptop: only the configured key may
get past the filter, and nothing else is kept or logged.
"""

import logging
from enum import Enum
from types import SimpleNamespace

import pytest

from jarvis.satellite.keys import key_filter, key_name


class Key(Enum):  # shaped like pynput.keyboard.Key
    ctrl_r = 1
    ctrl_l = 2
    space = 3


def char(c: str) -> SimpleNamespace:  # shaped like pynput.keyboard.KeyCode
    return SimpleNamespace(char=c, vk=ord(c))


def test_key_names_follow_pynput() -> None:
    assert key_name(Key.ctrl_r) == "ctrl_r"
    assert key_name(char("F")) == "f"
    assert key_name(None) is None  # pynput passes None for some unknown keys
    assert key_name(SimpleNamespace(char=None, vk=255)) is None


def test_only_the_push_to_talk_key_gets_through(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    events: list[str] = []
    on_press, on_release = key_filter(
        "ctrl_r", on_down=lambda: events.append("down"), on_up=lambda: events.append("up")
    )

    for key in (char("s"), char("e"), Key.ctrl_l, Key.space):  # typing a password, say
        on_press(key)
        on_release(key)
    assert events == []

    on_press(Key.ctrl_r)
    on_press(Key.ctrl_r)  # auto-repeat: deduplicated later by PushToTalk
    on_release(Key.ctrl_r)
    assert events == ["down", "down", "up"]
    assert caplog.records == []  # no key is ever logged


def test_a_letter_can_be_the_push_to_talk_key() -> None:
    events: list[str] = []
    on_press, _ = key_filter("f", on_down=lambda: events.append("down"), on_up=lambda: None)
    on_press(char("F"))  # Shift held
    assert events == ["down"]
