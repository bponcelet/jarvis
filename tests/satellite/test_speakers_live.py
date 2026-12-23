"""`jarvis eval speakers --live` through a fake microphone and key (ticket M3-04). The
voices are generated tones; names are neutral; only scores are kept."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

from jarvis.backends.fake import FakeSpeakerEncoder, FakeVoiceActivityDetector, voice_vector
from jarvis.satellite.speakers_live import live_command
from jarvis.services.household.store import Household, NewVoiceprint
from jarvis.shared.config import JarvisConfig
from tests.satellite.fakes import FakeInput, FakeKeys, device_table
from tests.satellite.test_enrol import configuration, say, settle

MODEL = FakeSpeakerEncoder().model_id
PITCHES = {"Camille": 200, "Alpha": 300}


def household(config: JarvisConfig, *, enrol: tuple[str, ...] = ("Camille", "Alpha")) -> None:
    home, _ = Household.open(config.database.url.get_secret_value())
    for name, role in (("Camille", "parent"), ("Alpha", "child")):
        profile = home.add(name, role, "fr")
        if name in enrol:
            prints = [NewVoiceprint(voice_vector(PITCHES[name]), 2.0, 20.0)] * 3
            home.enrol(profile.id, prints, model=MODEL, keep=10)
    home.close()


def start(
    config: JarvisConfig,
    names: list[str],
    fake_input: Any,
    keys: FakeKeys,
    out: io.StringIO,
    results: Path,
) -> asyncio.Future[int]:
    return asyncio.ensure_future(
        live_command(
            config,
            names,
            turns=2,
            table=device_table(),
            keys=keys,
            encoder=FakeSpeakerEncoder,
            vad=FakeVoiceActivityDetector,
            wake_word=lambda: None,
            open_input=fake_input,
            out=out,
            results=results,
        )
    )


async def test_each_member_then_a_guest_speaks_and_only_scores_are_kept(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    household(config)
    results = tmp_path / "results" / "speakers-live.md"
    results.parent.mkdir()
    fake_input, keys, out = FakeInput(), FakeKeys(), io.StringIO()
    task = start(config, ["Camille", "Alpha", "invité"], fake_input, keys, out, results)
    await settle()
    for pitch in (200, 200, 300, 300, 450, 450):
        await say(fake_input, keys, pitch)
    assert await asyncio.wait_for(task, 5) == 0
    shown = out.getvalue()
    assert shown.count("→ reconnu : Camille") == 2 and shown.count("→ reconnu : Alpha") == 2
    assert shown.count("→ personne de connu : invité") == 2
    # After each request, the nearest profiles, best first (Ben, 2026-12-13).
    closest = [line for line in shown.splitlines() if "voix les plus proches" in line]
    assert len(closest) == 6
    nearest = [line.split(": ", 1)[1].split(",")[0] for line in closest]
    assert nearest[:4] == ["Camille 1.00", "Camille 1.00", "Alpha 1.00", "Alpha 1.00"]
    assert "recognised 100.0%" in shown and "guests taken for a member 0.0%" in shown
    line = results.read_text("utf-8").splitlines()[-1]
    assert "Camille" not in line and "| 2 | 4 | 2 | 0 |" in line
    # Nothing else was written: the database, the results line and its details.
    written = [p.name for p in tmp_path.rglob("*") if p.is_file()]
    others = sorted(n for n in written if not n.startswith("household.sqlite3"))
    assert len(others) == 2 and others[1] == "speakers-live.md"
    assert others[0].startswith("speakers-live-") and others[0].endswith(".json")


async def test_a_member_not_enrolled_is_named_before_anyone_speaks(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    household(config, enrol=("Camille",))
    out = io.StringIO()
    code = await start(
        config, ["Camille", "Alpha"], FakeInput(), FakeKeys(), out, tmp_path / "r.md"
    )
    assert code == 1 and out.getvalue() == "" and not (tmp_path / "r.md").exists()


async def test_an_unknown_name_is_refused(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    household(config)
    code = await start(config, ["Beta"], FakeInput(), FakeKeys(), io.StringIO(), tmp_path / "r.md")
    assert code == 1


async def test_without_a_name_the_usage_is_printed_and_nothing_opened(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    code = await start(config, [], FakeInput(), FakeKeys(), io.StringIO(), tmp_path / "r.md")
    assert code == 2 and not (tmp_path / "r.md").exists()
