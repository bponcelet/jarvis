"""`jarvis talk`: hold the key, ask, release, hear the answer (ticket P-04).

The first voice loop of the prototype: push-to-talk, incremental transcription
(ADR 0009), the LLM streamed sentence by sentence into speech synthesis, and the
speaker. Each sentence plays as soon as it is synthesized while the model writes the
next ones. Pressing the key while Jarvis speaks stops the answer at once (barge-in):
playback, synthesis and generation. With `audio.mode: voice`, a tap starts the question
and the end of the voice ends it (M1-06); a tap while Jarvis speaks still interrupts.

Each turn prints its timings from the end of speech (key release or detected silence):
transcript, first token, first sentence and first audio (target: first audio under 1.8 s).
With a turn log, each turn is also written to `data/turns.jsonl` (conversation data, kept
30 days), and "Jarvis, note que ça n'a pas marché" copies the previous exchange to the
trial log (ticket P-08).
Audio stays in memory (AGENTS rule 4).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import statistics
import sys
import time
import uuid
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Protocol, TextIO
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt

from jarvis.satellite import streams
from jarvis.satellite.aec import EchoReference
from jarvis.satellite.capture import Microphone, Recording, utterances
from jarvis.satellite.chime import chime
from jarvis.satellite.devices import DeviceTable, select_device
from jarvis.satellite.end_of_speech import EndOfSpeech, how_to_speak, make_capture
from jarvis.satellite.keys import KeyListener
from jarvis.satellite.listen import LiveTranscription, _line_width
from jarvis.satellite.playback import Speaker
from jarvis.services.fast_intents.confirm import is_no, is_yes
from jarvis.services.fast_intents.stop import is_command, is_stop, is_stop_all
from jarvis.services.fast_intents.trial import is_trial
from jarvis.services.memory.personality import system_prompt
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.conversation import SHARED, Conversation
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn import Turn, data_block
from jarvis.services.orchestrator.turn_log import (
    ToolCallRecord,
    TurnLog,
    TurnRecord,
    utc_now,
)
from jarvis.services.scheduler.initiatives import pause_announcement
from jarvis.services.tool_hub.approvals import ApprovalResult
from jarvis.services.tool_hub.control import HALT, RESUME
from jarvis.services.tool_hub.plugin import PluginEvent, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.services.voice_hub.speakers import Identity, Outcome, named
from jarvis.shared.config import (
    AudioSettings,
    ConversationSettings,
    SpeakerIdSettings,
    TimerSettings,
    WakeWordSettings,
)
from jarvis.shared.engines import (
    AudioChunk,
    ChatMessage,
    EchoCanceller,
    EngineUnavailableError,
    LLMClient,
    Synthesizer,
    ToolCallRequest,
    Transcriber,
    TranscriptionSession,
    VoiceActivityDetector,
    WakeWordDetector,
)
from jarvis.shared.events import ToolCall, ToolStatus
from jarvis.shared.i18n import is_phrase, mentions, t
from jarvis.shared.sentences import sentences
from jarvis.shared.spoken import spoken_form

log = logging.getLogger(__name__)

QUIET_POLL_S = 0.05  # how often a waiting reminder looks again (M2-07)
MAX_NOTES = 8  # plugin messages waiting for the next answer
# A parent's answer is said at once to a requester who spoke this recently; else after
# their next turn (M3-08).
RESULT_AT_ONCE_S = 120.0
# How long it waits for Jarvis to be quiet (the person speaking, an answer) before it
# waits for their next turn instead.
RESULT_WAIT_S = 30.0
# A result kept longer than this is no longer news: dropped, never said (M3-08).
RESULT_KEEP_S = 12 * 3600.0
MAX_STOPPED = 256  # ring ids remembered as stopped
# After "je confirme ?", a bare "oui" or "non" this soon is not the model's (M3-06).
LAPSED_S = 60.0

TARGET_FIRST_AUDIO_MS = 1800


class PauseView(Protocol):
    """The household's "stop everything" pause, as `LivePause` reads it (M3-07)."""

    def paused(self) -> bool: ...

    def since(self) -> str | None: ...


class Playback(Protocol):
    """Where answers are played: the speaker, or a sink that only consumes (M1-03)."""

    async def play(self, chunks: AsyncIterable[AudioChunk]) -> bool: ...

    def stop(self) -> None: ...


async def _chunks(chunks: list[AudioChunk]) -> AsyncIterator[AudioChunk]:
    for chunk in chunks:
        yield chunk


class WatchedPlayback:
    """A `Playback` that says when Jarvis is speaking, for barge-in by voice (M1-08)."""

    def __init__(self, playback: Playback) -> None:
        self._playback = playback
        self.on_speaking: Callable[[bool], None] | None = None

    async def play(self, chunks: AsyncIterable[AudioChunk]) -> bool:
        """Jarvis speaks from its first chunk, not while the model writes its first sentence."""
        started = False

        async def watched() -> AsyncIterator[AudioChunk]:
            nonlocal started
            try:
                async for chunk in chunks:
                    if not started and self.on_speaking is not None:
                        started = True
                        self.on_speaking(True)
                    yield chunk
            finally:  # closing this generator closes the answer's, which stops the model
                close = getattr(chunks, "aclose", None)
                if close is not None:
                    await close()

        try:
            return await self._playback.play(watched())
        finally:
            if started and self.on_speaking is not None:
                self.on_speaking(False)

    def stop(self) -> None:
        self._playback.stop()


@dataclass
class _Ring:
    """A ring Jarvis heard of: a timer's or an alarm's, or a reminder's telling (M2-07)."""

    plugin_id: str
    heard: float  # when its event came (monotonic)
    # A reminder: how long after its telling "merci" still answers it; 0 for a ring.
    answerable: float = 0.0
    told: float | None = None  # when its words began to play: never, if skipped


@dataclass
class TurnTimings:
    """Milliseconds from the key release; None when the stage was not reached."""

    transcript: float
    first_token: float | None = None
    first_sentence: float | None = None
    first_audio: float | None = None
    interrupted: bool = False
    # How long the turn waited for the speaker once transcribed (M3-04); None: not asked.
    speaker_wait: float | None = None

    def line(self) -> str:
        def ms(value: float | None) -> str:
            return f"{value:.0f} ms" if value is not None else "-"

        stopped = " (interrupted)" if self.interrupted else ""
        wait = f"speaker wait {ms(self.speaker_wait)} | " if self.speaker_wait is not None else ""
        return (
            f"transcript {ms(self.transcript)} | {wait}first token {ms(self.first_token)} | "
            f"first sentence {ms(self.first_sentence)} | first audio {ms(self.first_audio)}"
            f"{stopped}"
        )


class Talk:
    """One conversation: answers each recording, stops speaking when the key is pressed.

    Answers and timer rings share the speaker, one at a time: a ring waits for the
    answer being spoken, and never plays while the key is held.

    The timers live in their plugin's process (M2-03): Jarvis plays the rings it is told
    about (`on_event`), and "stop" calls the plugin's stop tool through `policy`.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        synthesizer: Synthesizer,
        speaker: Playback,
        conversation: Conversation,
        out: TextIO,
        assistant_name: str = "Jarvis",
        timer_settings: TimerSettings | None = None,
        temperature: float = 0.15,
        memory: FactStore | None = None,
        turn_log: TurnLog | None = None,
        trial_log: TrialLog | None = None,
        clock: Callable[[], datetime] = utc_now,
        timezone: str | None = None,
        min_confidence: float = 0.0,
        identify: Callable[[AudioChunk], Awaitable[Identity]] | None = None,
        follow_up_s: float = 0.0,
        speaker_settings: SpeakerIdSettings | None = None,
        names: Callable[[], Mapping[str, str]] | None = None,
        pause: PauseView | None = None,
    ) -> None:
        """`identify`: who spoke a turn, from its audio (M3-04); without it, every turn is
        the household's, as before M3. `follow_up_s`: a turn started that soon after an
        answer heard to the end is a follow-up, which gets the exchange just heard.
        `pause`: "stop everything"'s; while it holds, "reprends" lifts it (M3-07)."""
        self._llm = llm
        self._pause = pause
        self._identify = identify
        self._follow_up_s = follow_up_s
        # When the last exchange was heard to the end, on the capture's clock; reset by
        # any turn heard since (a stop, a "Pardon ?"), so none picks up a stale one.
        self._heard_at = float("-inf")
        self._exchanged = False  # the turn in progress reached the model
        # "Qui me parle ?" was asked (M3-04): the request waits for the answer, in the
        # follow-up window. `speaker_settings`: the threshold and the speech it needs.
        self._who: _Asked | None = None
        # A call restated, waiting for the requester's yes in the follow-up window (M3-06).
        self._pending: _Pending | None = None
        # The last thing said asked "je confirme ?", in this language, until then
        # (monotonic): a late "oui" is answered without the model.
        # And what to say to it: `confirm.expired` after silence, else `confirm.not_done`.
        self._lapsed: tuple[str, float, str] | None = None
        # Drops both once the window closes unused: the voice is not kept past it.
        self._expiry: asyncio.TimerHandle | None = None
        self._speaker_settings = speaker_settings or SpeakerIdSettings()
        self._names = names  # profile id -> name: the answer to "qui me parle ?" names one
        # Below it, Jarvis asks again instead of answering (M1-14); 0: off.
        self._min_confidence = min_confidence
        # The follow-up window now open came from a "Pardon": a second one will not reopen it.
        self._pardon_opened = False
        # The household's zone: each question carries its date and time (M1-12).
        self._zone = ZoneInfo(timezone) if timezone else None
        self._synthesizer = synthesizer
        self._speaker = speaker
        self._conversation = conversation
        self._out = out
        self._name = assistant_name
        # The name before a made-up phrase ("Jarvis. Sous-titrage…"); (?!\w), not \b: a
        # name may end in punctuation.
        self._leading_name = re.compile(rf"^\W*{re.escape(assistant_name)}(?!\w)\W*", re.IGNORECASE)
        self._temperature = temperature
        self._memory = memory
        self._turn_log = turn_log
        self._trial_log = trial_log
        self._clock = clock
        self._last_answer: TurnRecord | None = None  # what "ça n'a pas marché" refers to
        self._noted: set[str] = set()
        self._reply: asyncio.Task[TurnTimings | None] | None = None
        self._speaking = asyncio.Lock()
        self._listening = False
        # When listening last started (monotonic, the registry's clock): its barge-in cut
        # the call in progress before "arrête tout" was heard (M3-07).
        self._listening_since: float | None = None
        # The rings' stop calls after "arrête tout": kept to their end (M3-07).
        self._stopping: set[asyncio.Future[Any]] = set()
        self._played_all = False  # the last reply was heard to the end
        # Called when a reply was heard to the end: the follow-up window opens (M1-09).
        self.on_finished: Callable[[], None] | None = None
        self._conversation_id = f"conv_{uuid.uuid4().hex}"
        rings = timer_settings or TimerSettings()
        # A ring not heard again for this long has stopped by itself (its timeout).
        self._ring_gone_s = max(60.0, 3 * rings.ring_interval_s)
        self._rings: dict[str, _Ring] = {}
        # When the last turn other than "stop" began: a reminder told before it is no
        # longer what "merci" or "d'accord" answer (review of M2-07).
        self._last_turn = float("-inf")
        self._stopped: set[str] = set()  # ring ids "stop" ended: a late ring is ignored
        self._playing: dict[str, asyncio.Task[None]] = {}  # one playback per ring id
        # Said after the next answer (`timer.missed`, `alarm.unanswered`), on whichever
        # device answers: one device today; "tells the person" waits for M3's voices.
        self._notes: list[PluginEvent] = []
        # Parents' answers waiting for their requester's next turn (M3-08): the profile
        # (None: a voice no profile matched), the sentence, its language. And when each
        # profile last spoke (monotonic), and the tellings under way.
        self._results: list[_Kept] = []
        self._telling_now = False  # a parent's answer is being played (M3-08)
        self._spoke: dict[str | None, float] = {}
        self._telling: set[asyncio.Task[None]] = set()
        self._closed = False  # Jarvis is stopping: no ring starts any more
        self._registry: ToolRegistry | None = None
        self.timings: list[TurnTimings] = []

    @property
    def registry(self) -> ToolRegistry | None:
        return self._registry

    @registry.setter
    def registry(self, registry: ToolRegistry | None) -> None:
        self._registry = registry
        if registry is not None:
            registry.on_event = self.on_event
            registry.on_approval_result = self.on_approval_result

    async def on_approval_result(self, result: ApprovalResult) -> None:
        """A parent's answer, or the time (M3-08): said at once if the requester spoke in
        the last `RESULT_AT_ONCE_S`, else after their next turn. Returns at once."""
        if self._closed:
            return
        lang = result.call.lang
        said = result.outcome.speech or t(f"tool.{result.outcome.status}", lang)
        if result.status == "allowed":  # then what came of it, from its envelope
            said = f"{t('approval.allowed', lang)} {said}"
        profile_id = result.call.profile_id
        spoke = self._spoke.get(profile_id, float("-inf"))
        if time.monotonic() - spoke > RESULT_AT_ONCE_S:
            self._keep_result(profile_id, said, lang)
            return
        task = asyncio.ensure_future(self._tell_result(profile_id, said, lang))
        self._telling.add(task)
        task.add_done_callback(self._told)

    async def told(self) -> None:
        """Wait until the parents' answers being told are said, or kept (evaluations)."""
        await asyncio.gather(*self._telling, return_exceptions=True)

    def _told(self, task: asyncio.Future[None]) -> None:
        self._telling.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            log.error("an approval result could not be told (%s)", type(exc).__name__)

    def _result_waits(self) -> bool:
        """Jarvis is busy for a parent's answer: listening, answering, or waiting for a
        yes or a name, which an "ok" to the answer must not give (review of M3-08 PR 3)."""
        lapsed = self._lapsed  # a late yes still gets "je n'ai rien fait": not after this
        return (
            self._listening
            or self._replying()
            or self._pending is not None
            or self._who is not None
            or (lapsed is not None and time.monotonic() < lapsed[1])
        )

    async def _tell_result(self, profile_id: str | None, said: str, lang: str) -> None:
        """Say a parent's answer once Jarvis is quiet; cut by a press, or still busy, it
        waits for the requester's next turn."""
        deadline = time.monotonic() + RESULT_WAIT_S
        while time.monotonic() < deadline and self._result_waits():
            await asyncio.sleep(QUIET_POLL_S)
        played = False
        with contextlib.suppress(EngineUnavailableError):
            async with self._speaking:  # checked again once the lock is ours: a ring held
                if self._closed:  # it, and a press may have come meanwhile
                    return
                if self._result_waits():
                    self._keep_result(profile_id, said, lang)
                    return
                self._print(f"jarvis: {said}")
                self._telling_now = True  # the name alone cuts it, as a press does
                try:
                    played = await self._speaker.play(self._synthesize(said, lang))
                finally:
                    self._telling_now = False
        if not played and not self._closed:
            self._keep_result(profile_id, said, lang)

    def _keep_result(self, profile_id: str | None, said: str, lang: str) -> None:
        if len(self._results) >= MAX_NOTES:  # the oldest goes: the newest is the one asked
            log.warning("approval result dropped: %d waiting", len(self._results))
            del self._results[0]
        self._results.append(_Kept(profile_id, said, lang, time.monotonic()))

    def _results_for(self, profile_id: str | None) -> list[_Kept]:
        """The results waiting for this speaker; those kept too long are dropped."""
        now = time.monotonic()
        old = [kept for kept in self._results if now - kept.at > RESULT_KEEP_S]
        if old:
            log.warning("approval result too old, dropped: %d", len(old))
            self._results = [kept for kept in self._results if kept not in old]
        return [kept for kept in self._results if kept.profile_id == profile_id]

    async def on_event(self, plugin_id: str, event: PluginEvent) -> None:
        """A plugin's event (ADR 0018): a ring is played, a message waits for the next
        answer. Returns at once: the plugin is not held while Jarvis speaks."""
        if self._closed:
            return
        if event.kind == "message":
            if len(self._notes) < MAX_NOTES:
                self._notes.append(event)
            return
        ring_id = event.ring_id or event.event_id
        if ring_id in self._stopped:
            return
        self._drop_notes({ring_id})  # a new telling replaces a reminder's note (M2-07)
        ring = _Ring(plugin_id, time.monotonic(), event.answerable_s or 0.0)
        if ring_id in self._playing and (before := self._rings.get(ring_id)) is not None:
            ring.told = before.told  # its earlier telling is still being said
        self._rings[ring_id] = ring
        if ring_id in self._playing:
            return  # the previous ring is still playing: rings do not pile up
        task = asyncio.create_task(self._ring(event, ring_id))
        self._playing[ring_id] = task
        task.add_done_callback(lambda done: self._forget(ring_id, done))

    def _forget(self, ring_id: str, task: asyncio.Task[None]) -> None:
        """A ring's task is over: forget it, but not the next telling's (review of M2-08)."""
        if self._playing.get(ring_id) is task:
            del self._playing[ring_id]

    async def close(self) -> None:
        """Jarvis is stopping: silence the rings being played, and start no other."""
        self._closed = True
        self._expire()
        await self._silence()
        for telling in list(self._telling):  # a parent's answer is not said after Jarvis
            telling.cancel()
        await asyncio.gather(*self._telling, return_exceptions=True)
        for stopping in list(self._stopping):  # Jarvis is stopping: its plugins too
            stopping.cancel()
        await asyncio.gather(*self._stopping, return_exceptions=True)

    async def _silence(self, keep: Collection[str] = ()) -> None:
        tasks = [task for ring_id, task in self._playing.items() if ring_id not in keep]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _local_now(self) -> datetime:
        assert self._zone is not None
        return self._clock().astimezone(self._zone)

    def interrupt(self) -> None:
        """Barge-in: stop the answer in progress (playback, synthesis, generation)."""
        if self._reply is not None and not self._reply.done():
            self._speaker.stop()
            self._reply.cancel()

    def listening(self) -> None:
        """The key is pressed: silence everything, answer or ring, while the person speaks."""
        self._listening = True
        if self._listening_since is None:  # the earliest since the last turn was heard
            # A press without a word, or the listening "Oui ?" opens, comes after the
            # barge-in that cut a call: the halt must still report that call.
            self._listening_since = time.monotonic()  # before the barge-in below
        if self._expiry is not None:  # the answer may be this: its turn decides
            self._expiry.cancel()
            self._expiry = None
        self.interrupt()
        self._speaker.stop()

    def not_listening(self) -> None:
        """The press made no question (too short, or nothing said): timers may ring again."""
        self._listening = False
        self._pardon_opened = False  # the window closed unused: the next start is fresh
        self._expire_later()

    def announce(self, text: str, lang: str) -> None:
        """Say `text` on its own, nobody having asked (the pause at start, M3-07); a press
        cuts it like an answer."""
        self._print(f"jarvis: {text}")

        async def say() -> TurnTimings | None:
            await self._say(text, lang)
            return None

        self._reply = asyncio.ensure_future(say())
        self._reply.add_done_callback(_log_announce_failure)

    def acknowledge(self, lang: str, then: Callable[[], None]) -> None:
        """The name alone: say "Oui ?" (wake.ack), then call `then` if it was heard."""
        self._listening = False
        self._pardon_opened = False
        self.interrupt()
        if self._telling_now:  # a parent's answer: kept, said after the next turn
            self._speaker.stop()
        self._played_all = False
        text = t("wake.ack", lang)
        self._print(f"jarvis: {text}")

        async def reply() -> TurnTimings | None:
            if await self._say(text, lang):
                then()
            self._expire_later()  # it replaced a turn whose end would have scheduled it
            return None

        self._reply = asyncio.ensure_future(reply())
        self._reply.add_done_callback(_log_failure)

    def answer(self, recording: Recording, session: TranscriptionSession) -> None:
        self._listening = False
        self.interrupt()
        self._played_all = False
        self._exchanged = False
        # Taken now, not in the task: a failed or cancelled turn must not leave it set.
        after_pardon, self._pardon_opened = self._pardon_opened, False
        # Who spoke, alongside the transcription, on the same audio in memory (M3-04).
        speaker = (
            None
            if self._identify is None
            else asyncio.ensure_future(self._identify(recording.audio))
        )
        # Since when listening went on: the calls a barge-in cut since are the halt's.
        cut_since = self._listening_since  # dropped once this turn is heard (`_answer`)
        self._reply = asyncio.ensure_future(
            self._answer(recording, session, after_pardon, speaker, cut_since=cut_since)
        )
        if speaker is not None:
            self._reply.add_done_callback(lambda _: speaker.cancel())
        self._reply.add_done_callback(self._record)
        self._reply.add_done_callback(self._finished)

    async def wait(self) -> BaseException | None:
        """Wait for the turn under way; returns what failed it, if anything (the
        evaluations tell a failed turn from one that declined)."""
        if self._reply is None:
            return None
        (result,) = await asyncio.gather(self._reply, return_exceptions=True)
        return result if isinstance(result, BaseException) else None

    async def _speaker_of(
        self, speaker: asyncio.Future[Identity] | None, timings: TurnTimings
    ) -> Identity | None:
        """Who spoke, waiting for it if needed; the wait goes into `timings` (M3-04)."""
        if speaker is None:
            return None
        started = time.perf_counter()
        try:
            identity = await speaker
        except Exception as exc:  # the turn goes on, as a guest's
            log.warning("speaker not identified (%s): a guest", type(exc).__name__)
            identity = Identity(Outcome.UNAVAILABLE, None, "guest", 0.0)
        timings.speaker_wait = (time.perf_counter() - started) * 1000
        return identity

    def _finished(self, task: asyncio.Task[TurnTimings | None]) -> None:
        if task is not self._reply:
            return  # a turn a newer one replaced: that one decides
        if task.cancelled() or task.exception() is not None or not self._played_all:
            # Interrupted, failed, or nothing said (a cough, a phrase Whisper makes up):
            # what waits for an answer keeps the time its window has left, no more.
            self._expire_later()
            return
        if self._exchanged:
            self._heard_at = time.perf_counter()  # the capture's clock
        self._expire_later()
        if self.on_finished is not None:
            self.on_finished()

    def _expire_later(self) -> None:
        """Drop what waits for an answer ("qui me parle ?", "je confirme ?") when the
        follow-up window closes, unless someone is speaking then: their turn decides by
        when they started (M3-06). The voice it holds is not kept past the window."""
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        if self._who is None and self._pending is None:
            return
        left = self._heard_at + self._follow_up_s - time.perf_counter()
        if left <= 0:
            self._expire()
        else:
            self._expiry = asyncio.get_running_loop().call_later(left, self._expire)

    def _expire(self) -> None:
        if self._expiry is not None:
            self._expiry.cancel()
        self._expiry = None
        self._who = self._pending = None

    def _record(self, task: asyncio.Task[TurnTimings | None]) -> None:
        if not task.cancelled() and task.exception() is None and (timing := task.result()):
            self.timings.append(timing)

    async def _answer(
        self,
        recording: Recording,
        session: TranscriptionSession,
        after_pardon: bool = False,
        speaker: asyncio.Future[Identity] | None = None,
        *,
        cut_since: float | None = None,
    ) -> TurnTimings | None:
        """`after_pardon`: heard in the follow-up window a "Pardon" opened. `speaker`:
        who spoke, being worked out; "stop" never waits for it. `cut_since` (monotonic):
        when listening began, for "arrête tout"."""
        released = recording.ended_monotonic

        def since_release() -> float:
            return (time.perf_counter() - released) * 1000

        try:
            transcript = await session.finish()
        except EngineUnavailableError as exc:
            self._print(f"jarvis: speech-to-text failed: {exc}")
            return None
        timings = TurnTimings(transcript=since_release())
        if not transcript.text:
            self._print("(nothing heard)")
            return None
        if self._made_up(transcript.text, transcript.lang):
            self._print(f"(nothing heard: a phrase Whisper makes up: {transcript.text!r})")
            return None
        question, lang = transcript.text, transcript.lang
        self._print(f"you: {question}")
        if self._listening_since == cut_since:  # a later press keeps its own (review of 3b)
            self._listening_since = None  # heard: the next halt reports what is cut after
        # Whatever this turn turns out to be, the exchange before it is no longer the last.
        heard_at, self._heard_at = self._heard_at, float("-inf")
        # Asked once per request: any turn after the question ends it, answer or not.
        asked, self._who = self._who, None
        pending, self._pending = self._pending, None  # so is "je confirme ?" (M3-06)
        # Kept until a turn reaches the model or the call runs: a stop, a "Pardon ?" or a
        # turn cut while the voice is worked out leaves the model's history as it was.
        lapsed = self._lapsed  # a restatement was the last thing the model's history holds
        if lapsed is not None and time.monotonic() >= lapsed[1]:
            self._lapsed = lapsed = None  # long ago: a bare "oui" is a remark of its own
        within = 0 <= recording.started_monotonic - heard_at <= self._follow_up_s
        if not within:
            asked = None  # "qui me parle ?" went unanswered: this turn is a request
            pending = None  # silence: the call restated is dropped, never run
        ended_at = self._clock() - timedelta(milliseconds=since_release())
        heard = TurnRecord(
            conversation_id=self._conversation_id,
            ended_at=ended_at,
            lang=lang,
            question=question,
            stt_ms=timings.transcript,
            stt_confidence=transcript.confidence,
        )
        # Commands without the model; written before speaking, which a key press may cut.
        # "Arrête tout" first: obeyed when unsure, never waiting for the speaker (M3-07).
        if is_stop_all(question, lang, self._name):
            waiting = pending or (asked.pending if asked is not None else None)
            return await self._halt(
                heard, timings, since_release, lang, waiting, cut_since=cut_since, speaker=speaker
            )
        # "Coupe le réveil" stops a ring; with nothing ringing, it is a request (M2-06).
        # "C'est noté" answers a reminder told since the last turn; else a remark (M2-07).
        if (
            is_stop(question, lang, self._name)
            or (self._ringing() and is_command(question, "intent.stop_ringing", lang, self._name))
            or (self._answerable() and is_command(question, "reminder.ack_words", lang, self._name))
        ):
            waiting = pending or (asked.pending if asked is not None else None)
            if waiting is not None:  # "stop" answered the question: a later yes was not late
                self._lapse(waiting, "confirm.not_done")  # first: a press may cut the stop
            said, failed = await self._stop(lang)
            self._log(heard.model_copy(update={"kind": "stop", "answer": " ".join(said)}))

            async def confirmations() -> AsyncIterator[AudioChunk]:
                for speech_text, speech_lang in said.items():
                    audio = self._synthesize(speech_text, speech_lang)
                    async with _closing(audio):
                        async for chunk in audio:
                            if timings.first_audio is None:
                                timings.first_audio = since_release()
                            yield chunk

            played = False
            try:
                with contextlib.suppress(EngineUnavailableError):
                    async with self._speaking:
                        played = await self._speaker.play(confirmations()) if said else True
                        # Nothing to confirm (no timer was ringing): nothing to follow up.
                        self._played_all = bool(said) and played
            finally:
                if failed and not played:  # its words cut: said after the next answer
                    self._note_ring_not_stopped(lang)
            self._print(timings.line())
            return timings
        if self._trial_log is not None and is_trial(question, lang, self._name):
            self._last_turn = time.monotonic()
            reply = self._note_trial(lang)
            self._log(heard.model_copy(update={"kind": "trial", "answer": reply}))
            self._played_all = await self._say(reply, lang)
            return None
        if transcript.confidence < self._min_confidence:
            # Whisper may have made the question up (the name alone came back as a
            # sentence, M1-14): ask again rather than answer it. After stop and the
            # trial note, which are safe to obey.
            self._print(f"(unsure: confidence {transcript.confidence:.2f})")
            reply = t("stt.unsure", lang)
            if self._listening_since is None:  # asked again, not heard (review of M3-07 3b):
                self._listening_since = cut_since  # a call cut before stays the halt's to say
            self._log(heard.model_copy(update={"kind": "unsure", "answer": reply}))
            self._print(f"jarvis: {reply}")
            played = await self._say(reply, lang)
            # In a noisy room, Whisper may make text up again each time listening reopens:
            # a "Pardon" heard in the window another "Pardon" opened does not reopen it.
            self._played_all = self._pardon_opened = played and not after_pardon
            if self._played_all and (pending is not None or asked is not None):
                # A short "oui" is what Whisper is most often unsure of: said again in
                # the window "Pardon ?" opens, it still answers (M3-06).
                self._pending, self._who = pending, asked
                self._exchanged = True
            return None  # a "Pardon ?": the repeated "c'est noté" still answers a reminder
        identity = await self._speaker_of(speaker, timings)
        self._spoke[identity.profile_id if identity is not None else None] = time.monotonic()
        if identity is not None:
            heard = heard.model_copy(
                update={
                    "profile_id": identity.profile_id,
                    "speaker_confidence": identity.confidence if identity.scored else None,
                    "speaker_wait_ms": timings.speaker_wait,
                }
            )
        langs = (lang,) if pending is None else (lang, pending.call.lang)
        if pending is not None and any(is_yes(question, x, self._name) for x in langs):
            await self._yes(pending, identity, heard)
            return None
        if pending is not None and any(is_no(question, x, self._name) for x in langs):
            await self._reply_alone(heard, t("confirm.cancelled", lang), pending)
            return None  # anything else drops the call too, and is a request of its own
        confirming = asked.pending if asked is not None else None
        profile_id = self._named(question) if asked is not None else None
        if confirming is not None and profile_id is None:
            # "Qui me parle ?" after a short yes, answered with a bare yes or no.
            if any(is_no(question, x, self._name) for x in (*langs, confirming.call.lang)):
                await self._reply_alone(heard, t("confirm.cancelled", lang), confirming)
                return None
            if any(is_yes(question, x, self._name) for x in (*langs, confirming.call.lang)):
                await self._reply_alone(heard, t("speaker.not_recognised", lang), confirming)
                return None
        answer_langs = langs if lapsed is None else (lang, lapsed[0])
        if (
            lapsed is not None
            and profile_id is None
            and any(
                is_yes(question, x, self._name) or is_no(question, x, self._name)
                for x in answer_langs
            )
        ):
            # The answer to "je confirme ?" came too late: never the model's to take, which
            # could answer "c'est fait" with nothing done (AGENTS rule 8).
            await self._reply_alone(heard, t(lapsed[2], lang))  # kept: insisting is no yes
            return None
        if profile_id is None:
            asked = None  # no member named: not an answer, a request of its own
        if asked is not None and profile_id is not None:  # both, or neither
            if confirming is not None and mentions(question, "confirm.no_words", lang):
                await self._reply_alone(heard, t("confirm.cancelled", lang), confirming)
                return None  # "non attends, c'est Camille…": not a yes
            if confirming is not None and profile_id != confirming.profile_id:
                await self._reply_alone(heard, t("confirm.not_requester", lang), confirming)
                return None  # another member's name: not the requester's yes
            if not self._answers(asked, identity, profile_id):
                await self._said_who(asked, identity, heard)
                return None
            if confirming is not None:  # the short yes was the requester's
                await self._run_confirmed(confirming, heard, question=asked.question)
                return None
            # The voice is the requester's: the request runs again, as theirs.
            self._log(heard.model_copy(update={"kind": "who", "answer": ""}))
            question, lang = asked.question, asked.lang
            heard = heard.model_copy(update={"question": question, "lang": lang})
        # "Reprends" (M3-07), only while paused: else a request for the model. After the
        # voice is known, and after "qui me parle ?", which it may ask.
        # The words first: the pause is read from the database only for them.
        if is_command(question, "intent.resume", lang, self._name) and self._paused():
            waiting = pending or confirming  # the call behind "qui me parle ?" too
            if waiting is not None:  # "reprends" answered the question: no later yes
                self._lapse(waiting, "confirm.not_done")
            await self._resume(heard, identity)
            return None
        self._last_turn = time.monotonic()
        self._lapsed = None  # this turn reaches the model: its history moves on
        follow_up = within and asked is None
        self._exchanged = True
        self._conversation.select(_thread(identity), follow_up=follow_up, now=self._last_turn)
        turn = Turn(
            self._llm,
            self._conversation,
            registry=self.registry,
            conversation_id=self._conversation_id,
            profile_id=identity.profile_id if identity is not None else None,
            role=identity.role if identity is not None else None,
            memory=self._memory,
            temperature=self._temperature,
            now=self._local_now if self._zone is not None else None,
            assistant_name=self._name,
            ask_who=asked is None and self._can_ask_who and _unidentified(identity),
            confirm=self._follow_up_s > 0 and _confirmable(identity),
        )

        async def text() -> AsyncIterator[str]:
            stream = turn.reply(question, lang)
            async with _closing(stream):
                async for piece in stream:
                    if timings.first_token is None:
                        timings.first_token = since_release()
                    yield piece

        # What plugins left for the next turn (a timer missed during a crash, M2-03): said
        # after the answer, which keeps its latency. Then the parents' answers waiting
        # for this speaker (M3-08).
        notes = list(self._notes)
        speaker_id = identity.profile_id if identity is not None else None
        results = self._results_for(speaker_id)

        async def speech() -> AsyncIterator[AudioChunk]:
            async with _closing(sentences(text())) as spoken:
                async for sentence in spoken:
                    if timings.first_sentence is None:
                        timings.first_sentence = since_release()
                    self._print(
                        f"{'jarvis:' if timings.first_audio is None else '       '} {sentence}"
                    )
                    audio = self._synthesize(sentence, lang)
                    async with _closing(audio):
                        async for chunk in audio:
                            if timings.first_audio is None:
                                timings.first_audio = since_release()
                            yield chunk
            if turn.awaiting is not None or turn.asked_who:
                notes.clear()  # the question that waits is the last thing said: later
                results.clear()
            for said, said_lang in [(note.speech(), note.lang) for note in notes] + [
                (kept.said, kept.lang) for kept in results
            ]:
                self._print(f"        {said}")
                audio = self._synthesize(said, said_lang)
                async with _closing(audio):
                    async for chunk in audio:
                        yield chunk

        restated = False  # the restatement of a call waiting for its yes was heard
        try:
            async with self._speaking:
                # Read again once the lock is ours: a telling this press cut is kept now.
                results[:] = self._results_for(speaker_id)
                timings.interrupted = not await self._speaker.play(speech())
                self._played_all = restated = not timings.interrupted
                if not timings.interrupted:
                    self._notes = [note for note in self._notes if note not in notes]
                    told = {id(kept) for kept in results}  # these, not their twins
                    self._results = [kept for kept in self._results if id(kept) not in told]
        except asyncio.CancelledError:
            timings.interrupted = True
            self._print(timings.line())
            raise
        except EngineUnavailableError as exc:
            self._print(f"jarvis: {exc}")
            self._played_all = await self._apologize(lang)
        finally:
            self._conversation.add(question, turn.answer, turn.trace)
            if turn.asked_who and self._played_all and identity is not None:
                # The request waits for who is speaking (M3-04), once the question is heard.
                self._who = _Asked(question, lang, identity.vector, identity.close)
            if turn.awaiting is not None:
                # The call waits for the yes, once its restatement is heard (M3-06).
                request, call = turn.awaiting
                waiting = _Pending(
                    request,
                    call,
                    _thread(identity),
                    identity.profile_id if identity is not None else None,
                    identity.vector if identity is not None else None,
                    anyone=identity is None or identity.outcome is Outcome.NOBODY_ENROLLED,
                )
                if restated:
                    self._pending = waiting
                    self._lapse(waiting, "confirm.expired")
                else:  # cut, or not said: no yes is taken, but the history holds the question
                    self._lapse(waiting, "confirm.not_done")
            tools = tuple(
                ToolCallRecord(
                    name=request.name,
                    arguments=dict(request.arguments),
                    status=str(outcome.status),
                    summary=outcome.summary,
                    data=dict(outcome.data),
                )
                for request, outcome in turn.calls
            )
            self._last_answer = self._log(
                heard.model_copy(
                    update={
                        "answer": turn.answer,
                        "tools": tools,
                        "fast_intent": turn.fast_intent,
                        "first_token_ms": timings.first_token,
                        "first_sentence_ms": timings.first_sentence,
                        "first_audio_ms": timings.first_audio,
                        "interrupted": timings.interrupted,
                    }
                )
            )
        self._print(timings.line())
        return timings

    def _log(self, record: TurnRecord) -> TurnRecord:
        """Write the turn to the turn log; a full disk, or tool data that cannot be written
        as JSON, never stops the conversation."""
        if self._turn_log is None:
            return record
        try:
            return self._turn_log.append(record)
        except (OSError, ValueError) as exc:
            self._print(f"jarvis: turn log not written: {exc}")
            return record

    def _note_trial(self, lang: str) -> str:
        """ "Ça n'a pas marché": the previous exchange goes to the trial log, once.

        Returns what to say."""
        assert self._trial_log is not None
        last = self._last_answer
        if last is None:
            text = t("trial.nothing_to_note", lang)
        elif last.id in self._noted:
            text = t("trial.already", lang)
        else:
            try:
                self._trial_log.add(last)
            except OSError as exc:
                self._print(f"jarvis: trial log not written: {exc}")
                text = t("tool.failed", lang)
            else:
                self._noted.add(last.id)
                self._print(f"(trial log: {last.id})")
                text = t("trial.noted", lang)
        return text

    def _ringing(self) -> bool:
        """Whether a timer or an alarm was heard recently enough to be still ringing."""
        return any(self._rings_now(ring) for ring in self._rings.values())

    def _answerable(self) -> bool:
        """Whether a reminder told since the last turn still waits for its "merci"."""
        return any(self._acknowledges(ring) for ring in self._rings.values())

    def _rings_now(self, ring: _Ring) -> bool:
        return not ring.answerable and time.monotonic() - ring.heard < self._ring_gone_s

    def _acknowledges(self, ring: _Ring) -> bool:
        """A reminder whose words were played, with no turn since (review of M2-07): a
        "merci" to another answer, or to a reminder never said, answers nothing."""
        told = ring.told
        return (
            told is not None
            and told > self._last_turn
            and time.monotonic() - told < ring.answerable
        )

    async def _halt(
        self,
        heard: TurnRecord,
        timings: TurnTimings,
        since_release: Callable[[], float],
        lang: str,
        waiting: _Pending | None,
        *,
        cut_since: float | None,
        speaker: asyncio.Future[Identity] | None,
    ) -> TurnTimings:
        """ "Arrête tout" (M3-07): the speech is already cut; the rings are silenced, then
        Jarvis's own "stop everything" halts and pauses, through `policy`, and only then
        are the ringing plugins told to stop, while its sentences are said one by one; a
        ring that would not stop is said after them. No follow-up window opens (it never
        sets `_played_all`): it means silence. A yes awaited is dropped (the halt denied
        its call). A second "Jarvis" cuts the words, never the halt or the rings' stop."""
        self._print("(stop everything)")
        if speaker is not None:
            speaker.cancel()  # anyone may stop Jarvis: who spoke is not needed
        if waiting is not None:
            self._lapse(waiting, "confirm.not_done")
        registry = self._registry
        # The silence, the halt and the start of the rings' stop calls, as one task kept
        # to its end: a press while it runs cuts this turn, never them (reviews of 3b).
        work = asyncio.ensure_future(self._halt_then_stop(lang, cut_since))
        self._keep(work)
        try:
            outcome, stopping = await asyncio.shield(work)
        except asyncio.CancelledError:
            ended = work.done() and not work.cancelled() and work.exception() is None
            known = work.result()[0] if ended else None
            halting = known is not None or (
                not work.done() and registry is not None and registry.can_stop_everything
            )
            self._log_halt(heard, known, "", halting=halting, interrupted=True)
            work.add_done_callback(lambda done: self._tell_later(done, lang))
            raise
        halting = outcome is not None  # None: not built in (no household pause)
        text = (
            t("halt.unavailable", lang)
            if outcome is None
            else outcome.speech or t(f"tool.{outcome.status}", lang)
        )
        timings.first_sentence = since_release()  # its words are known: no model to wait for
        self._print(f"jarvis: {text}")
        said = [text]

        def aloud(sentences: list[tuple[str, str]]) -> AsyncIterator[AudioChunk]:
            async def chunks() -> AsyncIterator[AudioChunk]:
                for sentence, its_lang in sentences:
                    audio = self._synthesize(sentence, its_lang)
                    async with _closing(audio):
                        async for chunk in audio:
                            if timings.first_audio is None:
                                timings.first_audio = since_release()
                            yield chunk

            return chunks()

        interrupted = False  # speech that fails is not cut: the halt was still done
        speaking = True  # what a press cuts: the words, or the silent wait for the rings
        told = False  # a ring that would not stop was said
        try:
            with contextlib.suppress(EngineUnavailableError):
                async with self._speaking:
                    sentences = [(part, lang) for part in _SENTENCE_END.split(text)]
                    interrupted = not await self._speaker.play(aloud(sentences))
            # Then, not speaking (the wake word is heard again, and no voice barges in),
            # the rings' stop: a ring that would not stop is said after.
            speaking = interrupted
            try:
                failed = await asyncio.shield(stopping)
            except Exception:  # its calls answer `failed` themselves; logged by `_keep`
                failed = {t("tool.failed", lang): lang}
            if failed:
                for failure in failed:
                    self._print(f"        {failure}")
                speaking = True
                with contextlib.suppress(EngineUnavailableError):
                    async with self._speaking:  # a press cuts it by cancelling this turn
                        await self._speaker.play(aloud(list(failed.items())))
                        said.extend(failed)
                        told = True
        except asyncio.CancelledError:
            self._log_halt(heard, outcome, " ".join(said), halting=halting, interrupted=speaking)
            if not told:  # a ring that would not stop is said after the next answer
                stopping.add_done_callback(lambda done: self._note_failed_stop(done, lang))
            raise
        self._log_halt(heard, outcome, " ".join(said), halting=halting, interrupted=interrupted)
        self._print(timings.line())
        return timings

    def _paused(self) -> bool:
        return self._pause is not None and self._pause.paused()

    async def _resume(self, heard: TurnRecord, identity: Identity | None) -> None:
        """Lift the pause through `policy` (a parent's, M3-07). A voice not identified is
        asked "qui me parle ?": the request runs again as the member who answers, whose
        voice must be recognised as theirs (never asked twice: that voice is identified).
        A recognised member who is no parent is told only a parent may; a voice that
        cannot be identified, with no way to ask, that it was not recognised."""
        lang = heard.lang
        registry = self._registry
        outcome = None
        if registry is not None:
            outcome = await registry.resume(
                conversation_id=self._conversation_id,
                lang=lang,
                profile_id=identity.profile_id if identity is not None else None,
                role=identity.role if identity is not None else None,
            )
        asking = False
        if outcome is None:  # not built in: nothing lifts the pause by voice
            reply = t("tool.failed", lang)
        elif outcome.denied:
            asking = self._can_ask_who and _unidentified(identity)
            if asking:
                reply = t("speaker.who", lang)
            elif identity is not None and identity.outcome is not Outcome.RECOGNISED:
                # Maybe a parent whose voice was not told (identification failed, no way
                # to ask): never "only a parent may" to a parent.
                reply = t("speaker.not_recognised", lang)
            else:
                reply = t("resume.parent_only", lang)
        else:
            reply = outcome.speech or t(f"tool.{outcome.status}", lang)
        tools = (
            ()
            if outcome is None
            else (
                ToolCallRecord(
                    name=RESUME,
                    arguments={"what": "initiatives"},
                    status=str(outcome.status),
                    summary=outcome.summary,
                    data=dict(outcome.data),
                ),
            )
        )
        self._log(heard.model_copy(update={"kind": "resume", "answer": reply, "tools": tools}))
        self._print(f"jarvis: {reply}")
        self._exchanged = asking  # the window opens for the answer, once it is heard
        self._played_all = await self._say(reply, lang)
        if asking and self._played_all and identity is not None:
            self._who = _Asked(heard.question, lang, identity.vector, identity.close)

    async def _halt_then_stop(
        self, lang: str, cut_since: float | None
    ) -> tuple[ToolOutcome | None, asyncio.Future[dict[str, str]]]:
        """Silence the rings, halt (None: not built in), then start the rings' stop
        calls: after the halt, which never waits for them (up to 4 s with a slow plugin)
        and so does not cut them."""
        ringing = await self._silence_rings()
        registry = self._registry
        outcome = None
        if registry is not None:
            outcome = await registry.stop_everything(
                conversation_id=self._conversation_id, lang=lang, cut_since=cut_since
            )
        stopping = asyncio.ensure_future(self._stop_rings(ringing, lang, quiet=True))
        self._keep(stopping)
        return outcome, stopping

    def _tell_later(self, work: asyncio.Future[Any], lang: str) -> None:
        """The halt's turn was cut before the rings' stop began: a ring that would not
        stop is said after the next answer."""
        if not work.cancelled() and work.exception() is None:
            _, stopping = work.result()
            stopping.add_done_callback(lambda done: self._note_failed_stop(done, lang))

    def _note_failed_stop(
        self, stopping: asyncio.Future[Any], lang: str, failed: Callable[[Any], bool] = bool
    ) -> None:
        """A ring that would not stop, its words cut ("stop" or "arrête tout"): never a
        silent failure (fourth review of M3-07 PR 3b). Its own words were for the moment;
        the note says it plainly, after the next answer. `failed`: whether the stop's
        result holds a failure (the halt's holds only failures)."""
        if self._closed or stopping.cancelled():
            return  # Jarvis is stopping
        if stopping.exception() is None and not failed(stopping.result()):
            return
        self._note_ring_not_stopped(lang)

    def _note_ring_not_stopped(self, lang: str) -> None:
        """Say after the next answer that a ring would not stop (none once Jarvis stops)."""
        if self._closed:
            return
        if len(self._notes) >= MAX_NOTES:
            log.warning("a ring was not stopped, and too much waits to say it")
            return
        log.warning("a ring was not stopped, told after the next answer")
        self._notes.append(
            PluginEvent(
                event_id=f"halt_{uuid.uuid4().hex[:12]}",
                kind="message",
                message="halt.ring_not_stopped",
                lang=lang,
            )
        )

    def _keep(self, task: asyncio.Future[Any]) -> None:
        """Keep a stop's own work ("stop", "arrête tout") to its end, whatever happens to
        its turn; Jarvis stopping cancels it (`close`)."""
        self._stopping.add(task)
        task.add_done_callback(self._stopping.discard)
        task.add_done_callback(_log_work_failure)

    def _log_halt(
        self,
        heard: TurnRecord,
        outcome: ToolOutcome | None,
        answer: str,
        *,
        halting: bool,
        interrupted: bool,
    ) -> None:
        """The halt's turn line, with its call's status when it has one."""
        tools = (
            ()
            if outcome is None
            else (
                ToolCallRecord(
                    name=HALT,
                    arguments={"what": "everything"},
                    status=str(outcome.status),
                    summary=outcome.summary,
                    data=dict(outcome.data),
                ),
            )
        )
        update = {
            "kind": "halt",
            "answer": answer,
            "fast_intent": HALT if halting else None,
            "tools": tools,
            "interrupted": interrupted,
        }
        self._log(heard.model_copy(update=update))

    async def _stop(self, lang: str) -> tuple[dict[str, str], bool]:
        """ "Stop" without the model (ADR 0018): the speech is already cut; the local
        rings are silenced, then each ringing plugin's stop tool runs through `policy`.

        Returns what to say, with its language, and whether a ring would not stop."""
        self._print("(stop)")
        # Kept to its end, the silence included (the plugins are told only after it): a
        # press cuts the turn, not the stop (M3-07 PR 3d); a ring that would not stop is
        # then said later.
        stopping = asyncio.ensure_future(self._silence_then_stop(lang))
        self._keep(stopping)
        try:
            outcomes = await asyncio.shield(stopping)
        except asyncio.CancelledError:
            stopping.add_done_callback(
                lambda done: self._note_failed_stop(
                    done, lang, failed=lambda said: any(bad for _, bad in said)
                )
            )
            raise
        except Exception:  # its calls answer `failed` themselves; logged by `_keep`
            return {t("tool.failed", lang): lang}, True
        return {speech: lang for speech, _ in outcomes}, any(bad for _, bad in outcomes)

    async def _silence_then_stop(self, lang: str) -> list[tuple[str, bool]]:
        """The silence, then the plugins' stop calls, in one kept task: a press during the
        silence must not keep the plugins from being told (review of M3-07 PR 3d)."""
        return await self._ring_stops(await self._silence_rings(), lang)

    async def _silence_rings(self) -> dict[str, set[str]]:
        """Silence what rings, here and at once; returns the rings to stop, by plugin."""
        ringing: dict[str, set[str]] = {}
        for ring_id, ring in self._rings.items():
            # Older rings stopped at their timeout; a reminder waits for its "merci".
            if self._rings_now(ring) or self._acknowledges(ring):
                ringing.setdefault(ring.plugin_id, set()).add(ring_id)
        # A reminder not yet told is not what "stop" or "merci" answers: it keeps waiting
        # for a quiet moment (third review of M2-07).
        waiting = {
            ring_id: ring
            for ring_id, ring in self._rings.items()
            if ring.answerable and ring.told is None
        }
        self._rings = waiting
        if len(self._stopped) > MAX_STOPPED:
            self._stopped.clear()  # old ids: their plugins stopped ringing them long ago
        stopped = {ring_id for ids in ringing.values() for ring_id in ids}
        self._stopped.update(stopped)
        self._drop_notes(stopped)
        await self._silence(keep=waiting)
        return ringing

    async def _stop_rings(
        self, ringing: dict[str, set[str]], lang: str, *, quiet: bool = False
    ) -> dict[str, str]:
        """Each ringing plugin's stop tool, through `policy`; returns what to say, with its
        language. `quiet` ("arrête tout"): only failures."""
        outcomes = await self._ring_stops(ringing, lang)
        return {speech: lang for speech, failed in outcomes if failed or not quiet}

    async def _ring_stops(self, ringing: dict[str, set[str]], lang: str) -> list[tuple[str, bool]]:
        """Each ringing plugin's stop tool, through `policy`: what to say of each, and
        whether it failed."""
        registry = self._registry
        if registry is None or not ringing:
            return []
        outcomes = await asyncio.gather(
            *(
                registry.stop(
                    plugin_id,
                    ring_ids,
                    conversation_id=self._conversation_id,
                    profile_id=None,  # "stop" never waits for the speaker (M3-04)
                    lang=lang,
                    # The default role (parent); a hidden tool, decided on the table alone
                    # (M3-05): no cell a parent changed stops a ringing alarm's "stop".
                    role=None,
                )
                for plugin_id, ring_ids in ringing.items()
            )
        )
        said: list[tuple[str, bool]] = []
        for outcome in outcomes:
            if outcome is None:
                continue
            if outcome.status is ToolStatus.DONE:
                if outcome.speech:
                    said.append((outcome.speech, False))
            else:  # the plugin is down, or `policy` said no: never a silent failure
                said.append((outcome.speech or t("tool.failed", lang), True))
        return said

    async def _ring(self, event: PluginEvent, ring_id: str) -> None:
        try:
            await self._ring_until_told(event, ring_id)
        finally:
            # At once, not in a done callback: a ring arriving in between would be taken
            # for this one still playing, and dropped (review of M2-08).
            if self._playing.get(ring_id) is asyncio.current_task():
                del self._playing[ring_id]

    async def _ring_until_told(self, event: PluginEvent, ring_id: str) -> None:
        if not event.answerable_s:
            await self._ring_once(event, ring_id)  # a ring comes again in 10 s if skipped
            return
        # A reminder is said twice, not every 10 s: it waits for the person to finish (key
        # held, follow-up window, an answer) until its second telling, and is never skipped
        # for good. Not said by then, it is said after the next answer (reviews of M2-07).
        # The first event's words are said: a reminder's tellings are the same words.
        first = time.monotonic() + event.answerable_s

        def deadline() -> float:
            # A telling that came while this one waits moves its deadline (review of M2-08:
            # it was dropped as "still playing", and only the note was left).
            ring = self._rings.get(ring_id)
            return ring.heard + ring.answerable if ring is not None and ring.answerable else first

        while time.monotonic() < deadline():
            await self._quiet(deadline() - time.monotonic())
            if await self._ring_once(event, ring_id):
                return
            await asyncio.sleep(QUIET_POLL_S)
        ring = self._rings.get(ring_id)
        if ring is not None and ring.told is None:
            del self._rings[ring_id]  # nothing to acknowledge: it was never said
        if ring_id not in self._stopped and len(self._notes) < MAX_NOTES:
            self._notes.append(
                event.model_copy(update={"kind": "message", "message": "reminder.after"})
            )

    async def _ring_once(self, event: PluginEvent, ring_id: str) -> bool:
        """Ring once; False when skipped because the person is speaking."""
        if self._listening:
            return False
        async with self._speaking:
            if ring_id in self._stopped:
                return True
            if self._listening:
                return False
            name = event.values.get("name")
            if event.answerable_s:
                self._print("(reminder)")
            else:
                self._print(f"(timer {name} ringing)" if name else "(timer ringing)")
            # The words are synthesized first, then played apart from the chime: barge-in
            # learns how loud Jarvis is from its first sound, and the chime is not speech.
            words: list[AudioChunk] = []
            with contextlib.suppress(EngineUnavailableError):  # the chime alone still rings
                speech = self._synthesize(event.speech(), event.lang)
                async with _closing(speech):
                    words = [chunk async for chunk in speech]
            if ring_id in self._stopped:
                return True
            if self._listening or (event.answerable_s and self._replying()):
                return False  # a question came during the synthesis: after its answer
            ring = self._rings.get(ring_id)
            if ring is not None:
                ring.told = time.monotonic()  # "stop" over the chime answers it too
            # Told over "je confirme ?": an "ok" now must not run the call (M3-06). The
            # call is dropped; a late yes still gets `confirm.expired`, not the model. A
            # "qui me parle ?" waits on: a name cannot answer a ring.
            self._pending = None
            if self._who is not None and self._who.pending is not None:
                self._who = None  # "qui me parle ?" for a yes: the call would run unrestated
            played = await self._speaker.play(_chunks([chime()]))
            if played and words and not self._listening:
                heard = await self._speaker.play(_chunks(words))
                # A reminder heard to the end: a bare "merci" answers it (M2-07). Not while
                # another ring waits to be said, or a question to be answered: listening
                # would silence them (review of M2-07).
                others = any(other != ring_id for other in self._playing)
                follow_up = self.on_finished
                if heard and event.answerable_s and not (others or self._replying()) and follow_up:
                    follow_up()
            return True

    def _drop_notes(self, ring_ids: Collection[str]) -> None:
        """Forget the `reminder.after` notes of these reminders: stopped, or told again
        (fourth review of M2-07)."""
        self._notes = [
            note
            for note in self._notes
            if not (note.message == "reminder.after" and note.ring_id in ring_ids)
        ]

    def _replying(self) -> bool:
        return self._reply is not None and not self._reply.done()

    async def _quiet(self, at_most_s: float) -> None:
        """Wait until Jarvis neither listens nor answers, for `at_most_s` at most."""
        deadline = time.monotonic() + at_most_s
        while time.monotonic() < deadline and (self._listening or self._replying()):
            await asyncio.sleep(QUIET_POLL_S)

    async def _apologize(self, lang: str) -> bool:
        return await self._say(t("error.engine_unavailable", lang), lang)

    def _made_up(self, text: str, lang: str) -> bool:
        """Whether `text` is only a phrase Whisper makes up on noise, maybe after the name
        (the prompt "Bonjour Jarvis." makes a leading name likely, M1-14)."""
        return is_phrase(self._leading_name.sub("", text), "stt.made_up", lang)

    @property
    def _can_ask_who(self) -> bool:
        """Whether "qui me parle ?" can be answered: a window to answer in, and the
        members' names to answer with."""
        return self._follow_up_s > 0 and self._names is not None

    def _named(self, text: str) -> str | None:
        """The member `text` names, if exactly one."""
        return named(text, self._names()) if self._names is not None else None

    def _answers(self, asked: _Asked, identity: Identity | None, profile_id: str) -> bool:
        """Whether the answer to "qui me parle ?" is the named member's voice and the
        requester's (M3-04). The name picks the profile; the voice must be recognised as
        that profile's (past the threshold, the best of all, ahead by the margin), with
        enough speech; when the request was embedded, pass `enrol_threshold` against it;
        and, when the request's voice was close to several members, be one of them."""
        settings = self._speaker_settings
        return (
            identity is not None
            and identity.outcome is Outcome.RECOGNISED
            and identity.profile_id == profile_id
            and identity.speech_s >= settings.min_speech_s
            # One turn against another, as enrolment compares samples: its threshold.
            and identity.same_voice(asked.vector, settings.enrol_threshold)
            and (not asked.close or profile_id in asked.close)
        )

    async def _said_who(self, asked: _Asked, identity: Identity | None, heard: TurnRecord) -> None:
        """The answer did not pass: too short, asked again once; else not recognised."""
        short = identity is None or identity.speech_s < self._speaker_settings.min_speech_s
        again = short and not asked.again
        key = "speaker.who_again" if again else "speaker.not_recognised"
        reply = t(key, asked.lang)
        if again:
            self._who = replace(asked, again=True)
            self._exchanged = True  # the window opens again once it is heard
        if asked.pending is not None:  # a late bare "oui" is still not the model's
            self._lapsed = (
                asked.pending.call.lang,
                time.monotonic() + LAPSED_S,
                "confirm.expired" if again else "confirm.not_done",
            )
        self._log(heard.model_copy(update={"kind": "who", "answer": reply}))
        self._print(f"jarvis: {reply}")
        self._played_all = await self._say(reply, asked.lang)

    async def _yes(self, pending: _Pending, identity: Identity | None, heard: TurnRecord) -> None:
        """A yes to the call restated (M3-06): it runs only when it is the requester's."""
        lang = heard.lang
        verdict = self._requester(pending, identity)
        if verdict == "yes":
            await self._run_confirmed(pending, heard)
            return
        if verdict == "who":  # a short "oui": who is speaking, then the yes counts
            self._who = _Asked(heard.question, lang, pending.vector, pending=pending)
            reply = t("speaker.who", lang)
        elif verdict == "sentence":  # a guest's short "oui": too short to compare
            self._pending = replace(pending, again=True)
            reply = t("confirm.say_sentence", lang)
        elif verdict == "unknown":  # maybe the requester, but the voice cannot tell
            reply = t("speaker.not_recognised", lang)
        else:
            reply = t("confirm.not_requester", lang)
        self._exchanged = verdict in ("who", "sentence")  # the window opens again, heard
        late = "confirm.expired" if self._exchanged else "confirm.not_done"
        await self._reply_alone(heard, reply, pending, late=late)

    def _requester(self, pending: _Pending, identity: Identity | None) -> str:
        """Whether the yes is the requester's: "yes", "no" (another voice), "unknown" (the
        voice cannot tell), or what to ask first ("who", "sentence"). Any voice before
        anyone enrols, or without speaker identification (no voice is known then: the
        household's default role decides, as for every turn). A member's request needs that
        member recognised; a short yes asks who is speaking. A guest's yes is compared with
        the request's own voice, kept for the window only, and needs a sentence for that;
        without the request's voice, nothing to compare."""
        if pending.anyone:
            return "yes"
        if identity is None:
            return "unknown"
        settings = self._speaker_settings
        if pending.profile_id is not None:
            if identity.outcome is Outcome.RECOGNISED:
                return "yes" if identity.profile_id == pending.profile_id else "no"
            return "who" if self._can_ask_who and _unidentified(identity) else "unknown"
        if pending.vector is None:
            return "unknown"  # nothing to compare the yes with: not taken as the requester's
        if identity.speech_s < settings.min_speech_s or identity.vector is None:
            return "unknown" if pending.again else "sentence"
        return "yes" if identity.same_voice(pending.vector, settings.enrol_threshold) else "no"

    async def _run_confirmed(
        self, pending: _Pending, heard: TurnRecord, *, question: str | None = None
    ) -> None:
        """Run the call on its yes, through the registry (`policy` decides again), and say
        its result from the envelope: "c'est fait" only for `done` (AGENTS rule 8). The
        model is not asked: the requester's history keeps the yes (`question`, when it came
        before "qui me parle ?"), the call and its result."""
        lang = pending.call.lang
        self._last_turn = time.monotonic()
        self._exchanged = True
        self._lapsed = None  # the call runs: the history gets its result
        # The call again, under an id of its own: its first id already has its refusal.
        request = replace(pending.request, id=f"call_{uuid.uuid4().hex[:12]}")
        registry = self.registry
        # Cut while it runs (a key press, the name): it may have acted, and the next turn
        # must know it may have (M3-06).
        outcome = ToolOutcome(ToolStatus.UNVERIFIED, "cancelled: its effect is unknown")
        cut = True
        try:
            if registry is None:  # the tools were unloaded meanwhile: nothing held any more
                outcome = ToolOutcome(ToolStatus.FAILED, "no tools", speech=t("tool.failed", lang))
            else:
                given_by = None if pending.anyone else pending.profile_id
                _, outcome = await registry.confirm(pending.call.id, lang=lang, given_by=given_by)
            cut = False
        except Exception as exc:  # not a cut: the registry failed
            log.exception("confirmed call failed (%s)", type(exc).__name__)
            outcome = ToolOutcome(ToolStatus.FAILED, type(exc).__name__)
            cut = False
        finally:
            reply = outcome.speech or t(f"tool.{outcome.status}", lang)
            source = registry.source(request.name) if registry is not None else "unknown"
            self._conversation.select(pending.thread, follow_up=False, now=self._last_turn)
            result = data_block(source, outcome, with_data=False)
            trace = (
                ChatMessage(role="assistant", content="", tool_calls=(request,)),
                ChatMessage(
                    role="tool", content=result, tool_call_id=request.id, name=request.name
                ),
            )
            self._conversation.add(question or heard.question, reply, trace)
            record = ToolCallRecord(
                name=request.name,
                arguments=dict(request.arguments),
                status=str(outcome.status),
                summary=outcome.summary,
                data=dict(outcome.data),
            )
            update = {"kind": "confirm", "answer": reply, "tools": (record,), "interrupted": cut}
            self._last_answer = self._log(heard.model_copy(update=update))
        self._print(f"jarvis: {reply}")
        self._played_all = await self._say(reply, lang)

    def _lapse(self, waiting: _Pending, key: str) -> None:
        """A call dropped without running: a bare yes or no soon after gets `key`, never
        the model, whose history still ends with the question (AGENTS rule 8)."""
        self._lapsed = (waiting.call.lang, time.monotonic() + LAPSED_S, key)

    async def _reply_alone(
        self,
        heard: TurnRecord,
        reply: str,
        waiting: _Pending | None = None,
        *,
        late: str = "confirm.not_done",
    ) -> None:
        """Say a fixed reply to an answer to "je confirme ?", logged as such. `waiting`:
        the call it was about, not run: the model's history still ends with its question,
        so a bare "oui" soon after is answered without the model either, with `late`."""
        if waiting is not None:
            self._lapse(waiting, late)
        self._log(heard.model_copy(update={"kind": "confirm", "answer": reply}))
        self._print(f"jarvis: {reply}")
        self._played_all = await self._say(reply, heard.lang)

    async def _say(self, text: str, lang: str) -> bool:
        """Say `text`; True when it was heard to the end."""
        with contextlib.suppress(EngineUnavailableError):
            async with self._speaking:
                return await self._speaker.play(self._synthesize(text, lang))
        return False

    def _synthesize(self, text: str, lang: str) -> AsyncIterator[AudioChunk]:
        """Speech for `text`, read in its spoken form ("moins 0 virgule 3 degré", P-04b)."""
        return self._synthesizer.synthesize(spoken_form(text, lang), lang)

    def _print(self, line: str) -> None:
        print(line, file=self._out, flush=True)


# Between two sentences of a fixed message: each is synthesized on its own, so that the
# first one is heard sooner ("J'arrête tout." before the pause is explained).
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, eq=False)  # compared by identity: twins are two results
class _Kept:
    """A parent's answer waiting for its requester's next answered turn (M3-08)."""

    profile_id: str | None
    said: str
    lang: str
    at: float  # monotonic: when it was kept


@dataclass(frozen=True)
class _Asked:
    """A request waiting for "qui me parle ?": its words, and its voice when embedded."""

    question: str
    lang: str
    vector: npt.NDArray[np.float32] | None
    close: tuple[str, ...] = ()  # the request's voice was close to these members
    again: bool = False  # asked a second time, after an answer too short
    pending: _Pending | None = None  # asked after a short yes: the call to run (M3-06)


@dataclass(frozen=True)
class _Pending:
    """A call restated for the requester's yes (M3-06): as the model asked it, as the
    registry holds it, and who asked; the voice is kept in memory for the window only."""

    request: ToolCallRequest
    call: ToolCall
    thread: str | None  # the requester's history, which keeps the call and its result
    profile_id: str | None  # the requester, when recognised
    vector: npt.NDArray[np.float32] | None
    anyone: bool  # nobody enrolled, or no identification: any voice may answer
    again: bool = False  # a guest's short yes was asked for a sentence


def _confirmable(identity: Identity | None) -> bool:
    """Whether a yes could be told the requester's (M3-06): before anyone enrols, a member
    recognised, or a voice embedded to compare it with. Otherwise no yes would pass: the
    turn says a confirmation is needed rather than ask for one."""
    return (
        identity is None
        or identity.outcome is Outcome.NOBODY_ENROLLED
        or identity.profile_id is not None
        or identity.vector is not None
    )


def _unidentified(identity: Identity | None) -> bool:
    """A voice that might be a member's, not identified: not recognised, too short, or
    close to another. Not one with nobody enrolled, nor one identification failed for."""
    return identity is not None and identity.outcome in (
        Outcome.UNKNOWN,
        Outcome.TOO_SHORT,
        Outcome.CLOSE,
    )


def _thread(identity: Identity | None) -> str | None:
    """The history a turn gets (M3-04): the member's own; the household's before anyone
    enrols, or without identification; none for a turn without a profile (a guest, a
    member not recognised, close voices: Ben's decision)."""
    if identity is None or identity.outcome is Outcome.NOBODY_ENROLLED:
        return SHARED
    return identity.profile_id


def _log_failure(task: asyncio.Task[TurnTimings | None]) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        log.error("reply to the name failed", exc_info=exc)


def _log_announce_failure(task: asyncio.Task[TurnTimings | None]) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        log.error("unprompted speech failed", exc_info=exc)


def _log_work_failure(task: asyncio.Future[Any]) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        log.error("a stop failed", exc_info=exc)


async def run_talk(
    settings: AudioSettings,
    table: DeviceTable,
    *,
    keys: KeyListener,
    transcriber: Transcriber,
    llm: LLMClient,
    synthesizer: Synthesizer,
    languages: Sequence[str],
    assistant_name: str,
    open_input: streams.InputOpener = streams.open_input,
    open_output: streams.OutputOpener = streams.open_output,
    out: TextIO = sys.stdout,
    warm_up: bool = True,
    tools: Callable[[], ToolRegistry] | None = None,
    timer_settings: TimerSettings | None = None,
    temperature: float = 0.15,
    memory: FactStore | None = None,
    personality: str = "",
    turn_log: TurnLog | None = None,
    trial_log: TrialLog | None = None,
    detector: VoiceActivityDetector | None = None,
    wake_word: WakeWordDetector | None = None,
    wake_settings: WakeWordSettings | None = None,
    timezone: str | None = None,
    echo: EchoCanceller | None = None,
    min_confidence: float = 0.0,
    conversation_settings: ConversationSettings | None = None,
    speaker_settings: SpeakerIdSettings | None = None,
    names: Callable[[], Mapping[str, str]] | None = None,
    identify: Callable[[AudioChunk], Awaitable[Identity]] | None = None,
    pause: PauseView | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> list[TurnTimings]:
    """Run until cancelled (Ctrl+C), then print the latency summary.

    `pause`: "stop everything"'s, kept across a restart: said at start (M3-07).
    `clock`: the current time (UTC), for the questions and the pause's sentence.

    `detector`: ends questions in `audio.mode: voice` (M1-06).
    `wake_word`: the name opens a question as a tap does (M1-07), with `wake_settings`.
    `echo`: removes Jarvis's own voice from the microphone, on loudspeakers (M1-13).
    `min_confidence`: below it, Jarvis asks again instead of answering (M1-14).

    `personality`: the text of the personality core, sent first in the system prompt (P-07).
    `turn_log`, `trial_log`: where turns and noted failures are written (P-08).

    `tools`: builds the tool registry; its plugins' rings play here (P-05, M2-03).
    `memory`: the remembered facts, sent with each question (P-06).
    `timezone`: the household's; each question carries its local date and time (M1-12).

    `warm_up`: ask the model for one token first, so that the first question does not
    wait for the model to load (15 s with Ollama) and finds the system prompt cached.
    """
    input_device = select_device(table, settings.input_device, "input", host_api=settings.host_api)
    output_device = select_device(
        table, settings.output_device, "output", host_api=settings.host_api
    )
    print(f"Microphone: {input_device.label()} ({input_device.host_api})", file=out)
    print(f"Speaker:    {output_device.label()} ({output_device.host_api})", file=out)
    print(
        how_to_speak(
            settings,
            "then Jarvis answers; press again to interrupt. Ctrl+C to quit.",
            wake_word=wake_word.word if wake_word is not None else None,
        ),
        file=out,
        flush=True,
    )

    def show_partial(text: str) -> None:
        width = _line_width()
        shown = text if len(text) <= width else "..." + text[-(width - 3) :]
        out.write("\r" + shown.ljust(width))
        out.flush()

    # The system prompt names what the plugins let Jarvis do (M1-15): it is written once
    # the registry is built, before the warm-up caches it.
    conversation = Conversation("", conversation_settings or ConversationSettings())
    with Speaker(output_device, open_output=open_output) as device:
        speaker = WatchedPlayback(device)
        talk = Talk(
            llm=llm,
            synthesizer=synthesizer,
            speaker=speaker,
            conversation=conversation,
            out=out,
            assistant_name=assistant_name,
            timer_settings=timer_settings,
            temperature=temperature,
            memory=memory,
            turn_log=turn_log,
            trial_log=trial_log,
            timezone=timezone,
            min_confidence=min_confidence,
            identify=identify,
            follow_up_s=settings.follow_up_s,
            speaker_settings=speaker_settings,
            names=names,
            clock=clock,
            pause=pause,
        )
        if tools is not None:
            talk.registry = tools()
        capabilities = talk.registry.capabilities(None, languages[0]) if talk.registry else []
        conversation.system = system_prompt(
            personality, assistant_name, languages[0], capabilities=capabilities
        )
        live = LiveTranscription(
            transcriber,
            languages,
            show_partial,
            on_started=talk.listening,
            on_abandoned=talk.not_listening,
        )

        def woken(score: float) -> None:
            print(f"(wake word heard: score {score:.4f})", file=out, flush=True)

        def name_alone() -> None:
            # A window as after an answer; with none configured, as long as after a tap.
            window = settings.follow_up_s or settings.listen_timeout_s

            def listen() -> None:
                if isinstance(capture, EndOfSpeech) and capture.open(window):
                    print(f"(listening for {window:g} s)", file=out, flush=True)

            talk.acknowledge(languages[0], then=listen)

        capture = make_capture(
            settings,
            detector,
            clock=time.perf_counter,
            live=live,
            wake_word=wake_word,
            wake=wake_settings,
            on_wake=woken,
            on_name_alone=name_alone,
        )
        if isinstance(capture, EndOfSpeech) and settings.follow_up_s > 0:

            def follow_up() -> None:
                if capture.open(settings.follow_up_s):
                    print(f"(follow-up: listening for {settings.follow_up_s:g} s)", file=out)

            talk.on_finished = follow_up
        if isinstance(capture, EndOfSpeech):
            speaker.on_speaking = capture.speaking  # barge-in by voice (M1-08)
        starting: asyncio.Task[None] | None = None
        try:
            if warm_up:
                if talk.registry is not None:
                    # The plugins' processes (M2-02), alongside the model's warm-up; a call
                    # waits for its plugin, and one that cannot start answers "failed".
                    starting = asyncio.create_task(talk.registry.start())
                print("Warming up the language model...", file=out, flush=True)
                await _warm_up(llm, conversation, out)
                if talk.registry is not None and talk.registry.chooses:
                    # Tool embeddings, beyond the budget (M2-01); the first run downloads them.
                    print("Loading the tool embeddings...", file=out, flush=True)
                    await talk.registry.warm_up()
            if echo is not None:
                # After the warm-up: the canceller hears its first reference with the
                # microphone, not 15 s of silence before it (review of M1-15).
                loop = asyncio.get_running_loop()
                device.on_played = EchoReference(echo, output_device.sample_rate, loop).played
            if pause is not None and pause.paused():  # once ready, before any question
                zone = ZoneInfo(timezone) if timezone else ZoneInfo("UTC")
                said = pause_announcement(pause.since(), now=clock(), zone=zone, lang=languages[0])
                talk.announce(said, languages[0])
            microphone = Microphone(input_device, open_input=open_input, echo=echo)
            async for recording in utterances(microphone, keys, capture):
                if live.shown:
                    out.write("\r" + " " * _line_width() + "\r")
                    live.shown = ""
                session = live.take()
                if session is None:  # not expected: the capture always starts one first
                    session = transcriber.open_session(languages)
                    session.feed(recording.audio)
                talk.answer(recording, session)
        finally:
            talk.interrupt()
            await talk.wait()
            await talk.close()
            if starting is not None:
                starting.cancel()
                await asyncio.gather(starting, return_exceptions=True)
            if talk.registry is not None:
                await talk.registry.aclose()
            await live.close()
            detection_ms = settings.end_silence_s * 1000 if settings.mode == "voice" else 0.0
            print(summarize(talk.timings, detection_ms=detection_ms), file=out, flush=True)
    return talk.timings


async def _warm_up(llm: LLMClient, conversation: Conversation, out: TextIO) -> None:
    started = time.perf_counter()
    try:
        stream = llm.stream_chat(conversation.messages("."), max_tokens=1)
        async with _closing(stream):
            async for _ in stream:
                pass
    except EngineUnavailableError as exc:
        print(f"jarvis: {exc}", file=out, flush=True)  # each answer will apologize
        return
    print(f"Language model ready in {time.perf_counter() - started:.1f} s.", file=out, flush=True)


@asynccontextmanager
async def _closing[T](stream: AsyncIterator[T]) -> AsyncIterator[AsyncIterator[T]]:
    """Close an async stream when leaving the block, even early: stops what feeds it."""
    try:
        yield stream
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()


def summarize(timings: Sequence[TurnTimings], *, detection_ms: float = 0.0) -> str:
    """Median time to first audio over answers that played (target from ticket P-04).

    `detection_ms`: the silence that ended each question in `audio.mode: voice` (M1-06).
    The timings start after it, but the target counts from when the voice stopped.
    """
    heard = [t.first_audio for t in timings if t.first_audio is not None and not t.interrupted]
    if not heard:
        return "No answer played."
    median = statistics.median(heard)
    waited = median + detection_ms
    verdict = "met" if waited < TARGET_FIRST_AUDIO_MS else "not met"
    if not detection_ms:
        return (
            f"{len(heard)} answers: first audio median {median:.0f} ms after the end of speech, "
            f"max {max(heard):.0f} ms (target < {TARGET_FIRST_AUDIO_MS} ms: {verdict})."
        )
    return (
        f"{len(heard)} answers: first audio median {median:.0f} ms after the end of speech "
        f"was detected, {waited:.0f} ms after the voice stopped, max "
        f"{max(heard) + detection_ms:.0f} ms (target < {TARGET_FIRST_AUDIO_MS} ms: {verdict})."
    )
