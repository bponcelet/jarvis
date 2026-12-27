"""Jarvis assembled from its configuration: what `uv run jarvis` starts (ticket P-09).

`prepare` reads what is on disk (personality core, memory, logs) before the slow engines
load, so that a missing file stops Jarvis at once. `run_jarvis` wires the engines, the
audio and the tools into the voice loop. The engines and the audio are passed in: the
command line gives the real ones, the end-to-end test the fakes.

Messages printed here are for the operator (English), not for the family.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field
from typing import TextIO

from sqlalchemy import make_url
from sqlalchemy.exc import SQLAlchemyError

from jarvis.satellite import streams
from jarvis.satellite.devices import DeviceTable
from jarvis.satellite.keys import KeyListener
from jarvis.satellite.talk import TurnTimings, run_talk
from jarvis.services.channel_telegram.approvals import TelegramApprover
from jarvis.services.channel_telegram.bot import BotApi
from jarvis.services.channel_telegram.channel import TelegramChannel, telegram_channel
from jarvis.services.household.database import where
from jarvis.services.household.store import Household, local_minute
from jarvis.services.memory.personality import load_core
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.audit import ActionLogError
from jarvis.services.tool_hub.plugin import PluginServices
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.voice_hub.speakers import SpeakerIdentifier, TurnSpeaker
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import (
    EchoCanceller,
    Embedder,
    LLMClient,
    SpeakerEncoder,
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
    # Who speaks (M3-04): the voice encoder, and a voice activity detector of its own to
    # measure each turn's speech (the capture's follows the live stream).
    speaker_encoder: SpeakerEncoder | None = None
    speech_detector: VoiceActivityDetector | None = None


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
    household: Household  # profiles and their roles, for `policy` (M3-01)


@contextmanager
def prepared(config: JarvisConfig, *, out: TextIO = sys.stdout) -> Iterator[Prepared]:
    """Open the personality core, the memory, the logs and the household database
    (migrated first); close the databases at the end.

    Raises `ValueError` if the personality core is missing (P-07), `MigrationError` if a
    migration fails (M3-01).
    """
    personality = load_core(config.personality.core_path)
    print(f"Personality: {config.personality.core_path}", file=out, flush=True)
    url = config.database.url.get_secret_value()
    household, migrated = Household.open(url)
    applied = f", {len(migrated.applied)} migrations applied" if migrated.applied else ""
    if migrated.kept is not None:
        applied += f"; delete its backup by hand, it holds every profile: {migrated.kept}"
    try:
        print(
            f"Household: {len(household.profiles())} profiles in {where(make_url(url))}{applied}",
            file=out,
            flush=True,
        )
        since = household.paused_since()
        if since is not None:  # "stop everything" (M3-07), kept across the restart
            local = local_minute(since, config.household.timezone)
            print(
                f"Paused since {local} ({config.household.timezone}): Jarvis's own initiatives "
                "wait; a parent lifts it (jarvis resume)",
                file=out,
                flush=True,
            )
        # An action still running when Jarvis stopped is marked so, never run again. A
        # log that cannot be swept (locked by a command) is told, not fatal: a call whose
        # line cannot be written is not run anyway.
        actions = household.action_log()
        try:
            interrupted = actions.interrupt()
            removed = actions.expire(config.database.action_log_days)
            # An approval still pending waited in the memory of the Jarvis that stopped:
            # no answer can run its call any more (M3-08, ADR 0021).
            expired = actions.expire_approvals()
            swept = (
                f"{len(actions)} lines ({interrupted} interrupted, {removed} removed, "
                f"older than {config.database.action_log_days} days)"
            )
            if expired:
                plural = "s" if expired > 1 else ""
                swept += f"; {expired} approval{plural} expired: Jarvis restarted while it waited"
        except (ActionLogError, SQLAlchemyError) as exc:
            swept = f"not swept ({type(exc).__name__}): run Jarvis again once it is free"
        print(f"Action log: {swept}", file=out, flush=True)
        memory = FactStore(config.memory.db_path)
    except BaseException:
        household.close()
        raise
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
        yield Prepared(personality, memory, turn_log, TrialLog(config.trial_log.path), household)
    finally:
        memory.close()
        household.close()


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

    phones: list[TelegramApprover] = []  # the parents' approvals, with a bot (M3-08)

    def tools() -> ToolRegistry:
        # Every plugin runs in its own process (ADR 0018); the timers and the memory too.
        services = PluginServices(config=config)
        # The roles come from the household database; a change made from the keyboard
        # is used at the next decision (M3-01).
        registry = ToolRegistry.load(
            services,
            policy=Policy(roles=ready.household.roles(), overrides=ready.household.permissions()),
            embedder=engines.embedder,
            max_per_turn=config.tools.max_per_turn,
            action_log=ready.household.action_log(),
            pause=ready.household,  # Jarvis's own "stop everything" (M3-07)
        )
        for approver in phones:  # without a bot, a call that needs approval says so
            registry.approver = approver
            approver.registry = registry
        return registry

    identify = None
    if engines.speaker_encoder is not None and engines.speech_detector is not None:
        identifier = SpeakerIdentifier.for_household(
            engines.speaker_encoder, ready.household, config.speaker_id
        )
        identify = TurnSpeaker(identifier, engines.speech_detector, config.audio.vad_threshold)

    async with _telegram(config, ready.household, out) as channel:
        if channel is not None and channel.approver is not None:
            phones.append(channel.approver)
        return await _run_talk(config, ready, engines, audio, tools, identify, out, warm_up)


def _telegram(
    config: JarvisConfig, household: Household, out: TextIO
) -> AbstractAsyncContextManager[TelegramChannel | None]:
    """The household's bot, read beside the voice while Jarvis runs (M3-08, ADR 0021);
    nothing without a token."""
    token = config.telegram.token
    if token is None:
        return contextlib.nullcontext(None)
    bot = BotApi(token.get_secret_value(), poll_timeout_s=config.telegram.poll_timeout_s)
    print(
        "Telegram: reading the household's bot (linking accounts, parents' approvals)",
        file=out,
        flush=True,
    )
    return telegram_channel(bot, household, lang=config.languages[0])


async def _run_talk(
    config: JarvisConfig,
    ready: Prepared,
    engines: Engines,
    audio: AudioIO,
    tools: Callable[[], ToolRegistry],
    identify: TurnSpeaker | None,
    out: TextIO,
    warm_up: bool,
) -> list[TurnTimings]:
    return await run_talk(
        config.audio,
        audio.table,
        pause=ready.household.pause_state(),  # said at start while paused (M3-07)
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
        conversation_settings=config.conversation,
        speaker_settings=config.speaker_id,
        names=lambda: {p.id: p.name for p in ready.household.profiles() if p.name},
        identify=identify,
    )
