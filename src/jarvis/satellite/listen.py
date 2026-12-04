"""`jarvis listen`: hold the push-to-talk key, speak, release, read the transcript (ticket P-02).

A manual check of speech-to-text before the voice loop exists, and the way to measure
transcription latency on real speech (target: 5 s of French in under 300 ms on the
RTX 5090). The recording stays in memory and is dropped after transcription (AGENTS
rule 4). The transcript is shown to the operator only, never logged.
"""

from __future__ import annotations

import statistics
import sys
import time
from collections.abc import Sequence
from typing import TextIO

from jarvis.satellite import streams
from jarvis.satellite.capture import Microphone, PushToTalk, utterances
from jarvis.satellite.devices import DeviceTable, select_device
from jarvis.satellite.keys import KeyListener
from jarvis.shared.config import AudioSettings
from jarvis.shared.engines import Transcriber

TARGET_MS = 300
TARGET_RANGE_S = (4.0, 6.0)  # "a 5 s utterance"


async def run_listen(
    settings: AudioSettings,
    table: DeviceTable,
    *,
    keys: KeyListener,
    transcriber: Transcriber,
    languages: Sequence[str],
    open_input: streams.InputOpener = streams.open_input,
    out: TextIO = sys.stdout,
) -> None:
    """Run until cancelled (Ctrl+C), then print the latency summary."""
    device = select_device(table, settings.input_device, "input", host_api=settings.host_api)
    print(f"Microphone: {device.label()} ({device.host_api})", file=out)
    print(
        f"Hold {settings.push_to_talk_key}, speak, release to see the transcript. Ctrl+C to quit.",
        file=out,
        flush=True,
    )

    push_to_talk = PushToTalk(
        min_utterance_s=settings.min_utterance_s,
        max_utterance_s=settings.max_utterance_s,
        pre_roll_s=settings.pre_roll_s,
    )
    timings: list[tuple[float, float]] = []
    try:
        microphone = Microphone(device, open_input=open_input)
        async for recording in utterances(microphone, keys, push_to_talk):
            started = time.perf_counter()
            transcript = await transcriber.transcribe(recording.audio, languages)
            elapsed_ms = (time.perf_counter() - started) * 1000
            timings.append((recording.audio.duration_s, elapsed_ms))
            print(
                f"{recording.audio.duration_s:.1f} s -> {elapsed_ms:.0f} ms "
                f"[{transcript.lang}, confidence {transcript.confidence:.2f}] "
                f"{transcript.text or '(nothing heard)'}",
                file=out,
                flush=True,
            )
    finally:
        print(summarize(timings), file=out, flush=True)


def summarize(timings: Sequence[tuple[float, float]]) -> str:
    """Median transcription time, overall and for utterances of about 5 s."""
    if not timings:
        return "Transcription: no utterance."
    overall = statistics.median(ms for _, ms in timings)
    low, high = TARGET_RANGE_S
    target = [ms for seconds, ms in timings if low <= seconds <= high]
    line = f"Transcription: median {overall:.0f} ms over {len(timings)} utterances"
    if target:
        median = statistics.median(target)
        verdict = "met" if median < TARGET_MS else "missed"
        line += (
            f"; {low:.0f}-{high:.0f} s utterances: median {median:.0f} ms over "
            f"{len(target)} (target < {TARGET_MS} ms: {verdict})"
        )
    return line + "."
