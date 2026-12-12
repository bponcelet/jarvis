"""`jarvis enrol` through a fake microphone and key (ticket M3-03). The "voice" is a
generated tone; nothing is recorded, and nothing but the database is written."""

from __future__ import annotations

import asyncio
import io
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jarvis.backends.fake import FakeSpeakerEncoder, FakeVoiceActivityDetector
from jarvis.satellite.devices import AudioDeviceError
from jarvis.satellite.enrol import enrol_command
from jarvis.services.household.store import Household
from jarvis.shared.config import (
    AudioSettings,
    DatabaseSettings,
    JarvisConfig,
    LLMSettings,
    SpeakerIdSettings,
)
from jarvis.shared.i18n import t
from tests.satellite.fakes import FakeInput, FakeKeys, device_table

DEVICE_RATE = 48_000


def configuration(folder: Path) -> JarvisConfig:
    return JarvisConfig(
        llm=LLMSettings(model="m"),
        database=DatabaseSettings(url=f"sqlite:///{(folder / 'household.sqlite3').as_posix()}"),  # type: ignore[arg-type]
        speaker_id=SpeakerIdSettings(backend="fake"),
        audio=AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0),
    )


def add_profile(config: JarvisConfig, name: str) -> None:
    home, _ = Household.open(config.database.url.get_secret_value())
    home.add(name, "parent", "fr")
    home.close()


async def settle() -> None:
    for _ in range(30):
        await asyncio.sleep(0)


async def say(fake_input: FakeInput, keys: FakeKeys, pitch: float, seconds: float = 2.5) -> None:
    """Hold the key and "read" a sentence: a tone through the 4-channel 48 kHz card."""
    keys.press()
    await settle()
    time = np.arange(int(DEVICE_RATE * seconds)) / DEVICE_RATE
    tone = (0.3 * np.sin(2 * np.pi * pitch * time)).astype(np.float32)
    for block in np.array_split(tone, len(tone) // 960):
        fake_input.feed(np.repeat(block[:, None], 4, axis=1))
    await settle()
    keys.release()
    await settle()


def start(
    config: JarvisConfig, name: str, fake_input: Any, keys: FakeKeys, out: io.StringIO
) -> asyncio.Future[int]:
    return asyncio.ensure_future(
        enrol_command(
            config,
            [name],
            reset=False,
            table=device_table(),
            keys=keys,
            encoder=FakeSpeakerEncoder,
            vad=FakeVoiceActivityDetector,
            wake_word=lambda: None,
            open_input=fake_input,
            out=out,
        )
    )


async def test_enrolment_writes_nothing_but_the_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = configuration(tmp_path)
    add_profile(config, "Camille")
    before = set(tmp_path.iterdir())
    written: list[str] = []
    watching = [True]

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if not watching[0]:
            return
        if (
            event == "open"
            and args[0] is not None
            and isinstance(args[0], (str, bytes, os.PathLike))
        ):
            mode, flags = args[1], args[2]
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
            )
            if writes:
                written.append(os.fsdecode(args[0]))
        elif event == "sqlite3.connect":
            written.append(os.fsdecode(args[0]))

    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    sys.addaudithook(audit)  # cannot be removed: `watching` turns it off
    try:
        fake_input, keys, out = FakeInput(), FakeKeys(), io.StringIO()
        task = start(config, "Camille", fake_input, keys, out)
        await settle()
        for _ in range(5):
            await say(fake_input, keys, 200)
        assert await asyncio.wait_for(task, 5) == 0
    finally:
        watching[0] = False
    database = tmp_path / "household.sqlite3"
    allowed = {str(database), f"{database}-wal", f"{database}-shm", f"{database}-journal"}
    assert {str(Path(path)) for path in written} <= allowed
    assert {p.name for p in set(tmp_path.iterdir()) - before} <= {
        "household.sqlite3-wal",
        "household.sqlite3-shm",
    }
    home, _ = Household.open(config.database.url.get_secret_value())
    assert len(home.voiceprints()) == 5
    home.close()
    printed = out.getvalue()
    assert t("enrol.stop_jarvis", "fr") in printed
    assert t("enrol.how.push_to_talk", "fr", key="ctrl_r") in printed
    assert keys.stopped and fake_input.stream.closed


async def test_an_unknown_profile_loads_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def never() -> Any:
        raise AssertionError("no engine before the profile is found")

    result = await enrol_command(
        configuration(tmp_path),
        ["Nobody"],
        reset=False,
        table=device_table(),
        keys=FakeKeys(),
        encoder=never,
        vad=never,
        wake_word=never,
    )
    assert result == 1 and "no such profile" in capsys.readouterr().err


async def test_a_busy_microphone_is_said(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    add_profile(config, "Camille")

    def busy(device: Any, *, on_block: Any) -> Any:
        raise AudioDeviceError("device unavailable")

    out = io.StringIO()
    result = await start(config, "Camille", busy, FakeKeys(), out)
    assert result == 1 and t("enrol.microphone_busy", "fr") in out.getvalue()


async def test_ctrl_c_stores_nothing_and_says_so(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    add_profile(config, "Camille")
    fake_input, keys, out = FakeInput(), FakeKeys(), io.StringIO()
    task = start(config, "Camille", fake_input, keys, out)
    await settle()
    await say(fake_input, keys, 200)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert t("enrol.interrupted", "fr") in out.getvalue()
    home, _ = Household.open(config.database.url.get_secret_value())
    assert home.voiceprints() == []
    home.close()
