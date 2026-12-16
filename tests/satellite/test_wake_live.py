"""`jarvis eval wake --live` through a fake microphone (ticket M1-07). The name is a loud
block the fake detector hears; only scores are kept."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import numpy as np

from jarvis.backends.fake import FakeWakeWordDetector
from jarvis.satellite.wake_live import wake_command
from tests.satellite.fakes import FakeInput, device_table
from tests.satellite.test_enrol import configuration, settle

BLOCKS_PER_FRAME = 4  # 960 samples at 48 kHz are 320 at 16 kHz; a frame is 1280
WINDOW, PAUSE = 50 * BLOCKS_PER_FRAME, 19 * BLOCKS_PER_FRAME  # 4 s, then 1.5 s


def feed(fake_input: FakeInput, loud: bool, blocks: int) -> None:
    for _ in range(blocks):
        fake_input.feed(np.full((960, 4), 0.9 if loud else 0.0, np.float32))


async def test_phrases_heard_or_missed_then_a_false_wake_and_only_scores_kept(
    tmp_path: Path,
) -> None:
    config = configuration(tmp_path)
    results = tmp_path / "results" / "wake-live.md"
    results.parent.mkdir()
    fake_input, out = FakeInput(), io.StringIO()
    task = asyncio.ensure_future(
        wake_command(
            config,
            turns=2,
            minutes=0.1,  # 6 s, 75 frames
            table=device_table(),
            wake_word=FakeWakeWordDetector,
            echo=lambda: None,
            open_input=fake_input,
            out=out,
            results=results,
        )
    )
    await settle()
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
    assert "heard 1 of 2 (50%), 1 false wakes (600.0 per hour)" in shown
    line = results.read_text("utf-8").splitlines()[-1]
    assert "| 2 | 0.1 | 0.50000 | 50% | 600.0 |" in line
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
