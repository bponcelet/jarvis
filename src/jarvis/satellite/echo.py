"""`jarvis echo`: hold the push-to-talk key, speak, release, hear yourself (ticket P-01).

A manual check of the microphone, the key and the speaker before the voice loop
exists. The recording is played back from memory and then dropped; nothing is
written to disk (AGENTS rule 4). Messages are for the operator, in English.
"""

from __future__ import annotations

import sys
from typing import TextIO

import numpy as np

from jarvis.satellite import streams
from jarvis.satellite.capture import Microphone, PushToTalk, utterances
from jarvis.satellite.devices import DeviceTable, select_device
from jarvis.satellite.keys import KeyListener
from jarvis.satellite.playback import Speaker
from jarvis.shared.config import AudioSettings


async def run_echo(
    settings: AudioSettings,
    table: DeviceTable,
    *,
    keys: KeyListener,
    open_input: streams.InputOpener = streams.open_input,
    open_output: streams.OutputOpener = streams.open_output,
    out: TextIO = sys.stdout,
) -> None:
    """Run until cancelled (Ctrl+C)."""
    input_device = select_device(table, settings.input_device, "input", host_api=settings.host_api)
    output_device = select_device(
        table, settings.output_device, "output", host_api=settings.host_api
    )
    print(f"Microphone: {input_device.label()} ({input_device.host_api})", file=out)
    print(f"Speaker:    {output_device.label()} ({output_device.host_api})", file=out)
    print(
        f"Hold {settings.push_to_talk_key}, speak, release to hear yourself. Ctrl+C to quit.",
        file=out,
        flush=True,
    )

    push_to_talk = PushToTalk(
        min_utterance_s=settings.min_utterance_s,
        max_utterance_s=settings.max_utterance_s,
        pre_roll_s=settings.pre_roll_s,
    )
    with Speaker(output_device, open_output=open_output) as speaker:
        microphone = Microphone(input_device, open_input=open_input)
        async for recording in utterances(microphone, keys, push_to_talk):
            samples = recording.audio.samples
            peak = float(np.abs(samples).max()) if len(samples) else 0.0
            level = f"{20 * np.log10(peak):.0f} dBFS" if peak > 0 else "silence"
            cut = " (cut at max_utterance_s)" if recording.truncated else ""
            print(f"{recording.audio.duration_s:.1f} s, peak {level}{cut}", file=out, flush=True)
            await speaker.play([recording.audio])
