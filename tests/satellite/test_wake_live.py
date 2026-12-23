"""`jarvis eval wake --live` through a fake microphone (ticket M1-07). The name is a loud
block the fake detector hears; only scores are kept."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import numpy as np
import pytest

from jarvis.backends.fake import FakeEchoCanceller, FakeWakeWordDetector
from jarvis.satellite.wake_live import wake_command
from jarvis.services.household.enrolment import load_sentences
from jarvis.shared.i18n import t
from tests.satellite.fakes import FakeInput, device_table
from tests.satellite.test_enrol import configuration, settle

BLOCKS_PER_FRAME = 4  # 960 samples at 48 kHz are 320 at 16 kHz; a frame is 1280
WINDOW, PAUSE = 50 * BLOCKS_PER_FRAME, 19 * BLOCKS_PER_FRAME  # 4 s, then 1.5 s
WARM_UP = 6 * BLOCKS_PER_FRAME  # 0.5 s before the first phrase is shown


def feed(fake_input: FakeInput, loud: bool, blocks: int) -> None:
    for _ in range(blocks):
        fake_input.feed(np.full((960, 4), 0.9 if loud else 0.0, np.float32))


async def test_phrases_heard_or_missed_then_a_false_wake_and_only_scores_kept(
    tmp_path: Path,
) -> None:
    config = configuration(tmp_path)
    results = tmp_path / "results" / "wake-live.md"
    results.parent.mkdir()
    fake_input, out, echo = FakeInput(), io.StringIO(), FakeEchoCanceller()
    task = asyncio.ensure_future(
        wake_command(
            config,
            turns=2,
            minutes=0.1,  # 6 s, 75 frames
            table=device_table(),
            wake_word=FakeWakeWordDetector,
            echo=lambda: echo,
            open_input=fake_input,
            out=out,
            results=results,
        )
    )
    await settle()
    feed(fake_input, False, WARM_UP - BLOCKS_PER_FRAME)
    await settle()
    assert "Phrase 1" not in out.getvalue()  # shown once the microphone hears the room
    feed(fake_input, False, BLOCKS_PER_FRAME + 1)
    await settle()
    assert "Phrase 1 sur" in out.getvalue()
    feed(fake_input, True, 20)  # the first phrase: the name, heard
    feed(fake_input, False, WINDOW - 20 + PAUSE)
    feed(fake_input, False, WINDOW + PAUSE)  # the second: nothing said
    feed(fake_input, False, 100)  # without the word, but for one loud moment
    feed(fake_input, True, 20)
    feed(fake_input, False, 300)
    assert await asyncio.wait_for(task, 5) == 0
    shown = out.getvalue()
    assert shown.count("→ entendu") == 1 and shown.count("→ manqué") == 1
    assert shown.count("déclenché sans le mot") == 1
    assert "heard 1 of 2 (50%), 1 false wake (600.0 per hour)" in shown
    line = results.read_text("utf-8").splitlines()[-1]
    assert "| 2 | 0.1 | 0.50000 | 50% | 600.0 |" in line
    assert echo.heard > 0  # opened as `jarvis talk` opens it: through the echo canceller
    scores = next(p for p in results.parent.iterdir() if p.suffix == ".json")
    assert line.endswith(f"| {scores.name} |")
    # Nothing else was written: the results line and its scores, no audio.
    written = sorted(p.name for p in tmp_path.rglob("*") if p.is_file())
    assert len(written) == 2 and all(name.startswith("wake-live") for name in written)


async def test_without_the_wake_word_the_session_does_not_start(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    code = await wake_command(
        config,
        turns=2,
        minutes=0.1,
        table=device_table(),
        wake_word=lambda: None,
        echo=lambda: None,
        open_input=FakeInput(),
        out=io.StringIO(),
        results=tmp_path / "wake-live.md",
    )
    assert code == 2 and not list(tmp_path.iterdir())


async def test_ctrl_c_keeps_nothing(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    results = tmp_path / "results" / "wake-live.md"
    results.parent.mkdir()
    fake_input, out = FakeInput(), io.StringIO()
    task = asyncio.ensure_future(
        wake_command(
            config,
            turns=1,
            minutes=1,
            table=device_table(),
            wake_word=FakeWakeWordDetector,
            echo=lambda: None,
            open_input=fake_input,
            out=out,
            results=results,
        )
    )
    await settle()
    feed(fake_input, False, WARM_UP + WINDOW + PAUSE + 40)  # into the part without the word
    await settle()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert t("wake_session.interrupted", "fr") in out.getvalue()
    assert not list(results.parent.iterdir())


async def test_each_phrase_is_said_twice_by_default(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    fake_input, out = FakeInput(), io.StringIO()
    task = asyncio.ensure_future(
        wake_command(
            config,
            turns=None,
            minutes=0,
            table=device_table(),
            wake_word=FakeWakeWordDetector,
            echo=lambda: None,
            open_input=fake_input,
            out=out,
            results=tmp_path / "wake-live.md",
        )
    )
    await settle()
    phrases = load_sentences("fr", file="wake_session.yaml")
    feed(fake_input, False, WARM_UP + 2 * len(phrases) * (WINDOW + PAUSE) + 8)
    assert await asyncio.wait_for(task, 5) == 0
    assert f"Phrase {2 * len(phrases)} sur {2 * len(phrases)}" in out.getvalue()


def test_the_english_phrases_load_and_all_say_the_name() -> None:
    english = load_sentences("en", file="wake_session.yaml")
    assert english and all("Jarvis" in phrase for phrase in english)
