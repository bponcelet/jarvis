"""`jarvis eval wake --live`: the wake word on the household's microphone (ticket M1-07).

Run at the server's keyboard with Jarvis stopped, like `jarvis enrol`. The microphone is
opened as `jarvis talk` opens it (device, resampling, echo canceller), so the detector
hears what it hears in use. Audio stays in memory and is dropped once scored (AGENTS
rule 4); only scores are kept (`jarvis.evals.wake_live`).
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import TextIO

from jarvis.evals import wake_live
from jarvis.satellite import streams
from jarvis.satellite.capture import Microphone
from jarvis.satellite.devices import (
    AudioDeviceError,
    AudioSupportMissingError,
    DeviceTable,
    select_device,
)
from jarvis.services.household.enrolment import load_sentences
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import AudioArray, EchoCanceller, WakeWordDetector
from jarvis.shared.i18n import t

USAGE = "use `jarvis eval wake --live [--turns N] [--minutes M]`"


async def wake_command(
    config: JarvisConfig,
    *,
    turns: int | None,
    minutes: float,
    table: DeviceTable,
    wake_word: Callable[[], WakeWordDetector | None],
    echo: Callable[[], EchoCanceller | None],
    open_input: streams.InputOpener = streams.open_input,
    out: TextIO = sys.stdout,
    results: Path = wake_live.LIVE_RESULTS,
) -> int:
    """Run the wake-word session; returns the exit code. `turns`: None says each phrase
    twice, so that every phrase weighs the same in the rate heard."""
    if (turns is not None and turns < 1) or minutes < 0:
        print(f"jarvis: {USAGE}", file=sys.stderr)
        return 2
    detector = wake_word()
    if detector is None:
        print("jarvis: the wake word is off (wake_word.enabled: false)", file=sys.stderr)
        return 2
    lang = config.languages[0]
    phrases = load_sentences(lang, file="wake_session.yaml")
    turns = 2 * len(phrases) if turns is None else turns
    threshold = (
        config.wake_word.threshold if config.wake_word.threshold is not None else detector.threshold
    )
    device = select_device(
        table, config.audio.input_device, "input", host_api=config.audio.host_api
    )
    microphone = Microphone(device, open_input=open_input, echo=echo())
    print(t("enrol.stop_jarvis", lang, name=config.assistant_name), file=out, flush=True)
    blocks = _blocks(microphone)
    try:
        run = await wake_live.run_session(
            detector,
            blocks,
            phrases=phrases,
            turns=turns,
            minutes=minutes,
            threshold=threshold,
            model=Path(config.wake_word.model_path).name,
            lang=lang,
            out=out,
        )
    except AudioSupportMissingError:  # no sound support: not a busy device
        raise
    except AudioDeviceError:
        print(t("enrol.microphone_busy", lang, name=config.assistant_name), file=out, flush=True)
        return 1
    except asyncio.CancelledError:  # Ctrl+C: nothing is kept
        print(t("wake_session.interrupted", lang), file=out, flush=True)
        raise
    finally:
        await blocks.aclose()
    print(wake_live.report(run), file=out, flush=True)
    try:
        print(f"Saved to {wake_live.save(run, results)}", file=out, flush=True)
    except (OSError, ValueError) as exc:  # ValueError: a score that is not a number
        print(f"jarvis: results not saved: {exc}", file=sys.stderr)
        return 1
    return 0


async def _blocks(microphone: Microphone) -> AsyncGenerator[AudioArray, None]:
    """The microphone's blocks, mono at `CAPTURE_SAMPLE_RATE`, as they come."""
    ready: asyncio.Queue[AudioArray] = asyncio.Queue()
    try:
        microphone.start(ready.put_nowait)  # closed even when starting fails
        while True:
            yield await ready.get()
    finally:
        microphone.close()
