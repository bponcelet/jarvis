"""Jarvis assembled from its configuration: what `uv run jarvis` starts (ticket P-09).

`prepare` reads what is on disk (personality core, memory, logs) before the slow engines
load, so that a missing file stops Jarvis at once. `run_jarvis` wires the engines, the
audio and the tools into the voice loop. The engines and the audio are passed in: the
command line gives the real ones, the end-to-end test the fakes.

Messages printed here are for the operator (English), not for the family.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TextIO

from jarvis.satellite import streams
from jarvis.satellite.devices import DeviceTable
from jarvis.satellite.keys import KeyListener
from jarvis.satellite.talk import TurnTimings, run_talk
from jarvis.services.memory.personality import load_core
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.scheduler.timers import Timers
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import (
    EchoCanceller,
    Embedder,
    LLMClient,
    Synthesizer,
    Transcriber,
    VoiceActivityDetector,
    WakeWordDetector,
)


@dataclass(frozen=True)
class Engines:
    transcriber: Transcriber
    synthesizer: Synthesizer
    llm: LLMClient
    detector: VoiceActivityDetector | None = None  # ends questions in audio.mode: voice
    wake_word: WakeWordDetector | None = None  # opens questions when enabled (M1-07)
    echo: EchoCanceller | None = None  # on loudspeakers (M1-13)
    embedder: Embedder | None = None  # chooses the tools of a turn (M2-01)


@dataclass(frozen=True)
class AudioIO:
    """The sound card and the push-to-talk key."""

    table: DeviceTable
    keys: KeyListener
    open_input: streams.InputOpener = field(default=streams.open_input)
    open_output: streams.OutputOpener = field(default=streams.open_output)


@dataclass(frozen=True)
class Prepared:
    """What Jarvis reads from disk before the engines load."""

    personality: str
    memory: FactStore
    turn_log: TurnLog
    trial_log: TrialLog


@contextmanager
def prepared(config: JarvisConfig, *, out: TextIO = sys.stdout) -> Iterator[Prepared]:
    """Open the personality core, the memory and the logs; close the memory at the end.

    Raises `ValueError` if the personality core is missing (P-07).
    """
    personality = load_core(config.personality.core_path)
    print(f"Personality: {config.personality.core_path}", file=out, flush=True)
    memory = FactStore(config.memory.db_path)
    try:
        print(f"Memory: {len(memory.all())} facts in {config.memory.db_path}", file=out, flush=True)
        turn_log = TurnLog(
            config.turn_log.path,
            model=config.llm.model,
            voice=config.tts.voice,
            audio_mode=config.audio.mode,
            retention_days=config.turn_log.retention_days,
        )
        removed = turn_log.prune()
        print(
            f"Turn log: {len(turn_log)} turns in {config.turn_log.path} ({removed} removed, "
            f"older than {config.turn_log.retention_days} days); "
            f"trial log: {config.trial_log.path}",
            file=out,
            flush=True,
        )
        yield Prepared(personality, memory, turn_log, TrialLog(config.trial_log.path))
    finally:
        memory.close()


async def run_jarvis(
    config: JarvisConfig,
    ready: Prepared,
    engines: Engines,
    audio: AudioIO,
    *,
    out: TextIO = sys.stdout,
    warm_up: bool = True,
) -> list[TurnTimings]:
    """Run the voice loop until cancelled; returns the timings of each answer."""

    def tools(timers: Timers) -> ToolRegistry:
        services = PluginServices(config=config, timers=timers, memory=ready.memory)
        return ToolRegistry.load(
            services, embedder=engines.embedder, max_per_turn=config.tools.max_per_turn
        )

    return await run_talk(
        config.audio,
        audio.table,
        keys=audio.keys,
        transcriber=engines.transcriber,
        llm=engines.llm,
        synthesizer=engines.synthesizer,
        languages=config.languages,
        assistant_name=config.assistant_name,
        open_input=audio.open_input,
        open_output=audio.open_output,
        out=out,
        warm_up=warm_up,
        tools=tools,
        timer_settings=config.timers,
        temperature=config.llm.temperature,
        memory=ready.memory,
        personality=ready.personality,
        turn_log=ready.turn_log,
        trial_log=ready.trial_log,
        detector=engines.detector,
        wake_word=engines.wake_word,
        wake_settings=config.wake_word,
        timezone=config.household.timezone,
        echo=engines.echo,
        min_confidence=config.stt.min_confidence,
    )
