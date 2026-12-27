"""The household driver of the tool-calling suite (ticket M3-10, PR 2).

A scripted case (a voice, the parents' phones, follow-ups) goes through the voice loop,
`Talk`, as `jarvis talk` would run it: fixed members, one per role, with made-up names
and voices; each utterance heard as the case says; the phones answering as scripted.
Nothing is recorded or played: the audio is a generated array in memory, the answers
are kept as text (AGENTS rule 4).

Each utterance's identity comes from the real decision (`decide`, `score`) on made-up
voices, with the configuration's thresholds: a script the configuration cannot hear as
written fails the case. What each turn did comes from its own records (the calls Talk
logged for it), what it said from the synthesizer; the action log gives `policy`'s
decisions and the runs. A model that fails stops the run, as it does outside a script.
"""

from __future__ import annotations

import asyncio
import io
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from jarvis.backends.fake import FakeTranscriber
from jarvis.evals.playback import Sink
from jarvis.satellite.capture import Recording
from jarvis.satellite.talk import Talk
from jarvis.services.household.enrolment import score
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn_log import TurnLog, TurnRecord
from jarvis.services.policy.policy import Role
from jarvis.services.tool_hub.approvals import ApprovalEnd, ApprovalRequest
from jarvis.services.voice_hub.speakers import Identity, Outcome, decide
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioChunk, LLMDelta

if TYPE_CHECKING:
    from jarvis.evals.tools import Case
    from jarvis.services.household.store import Household
    from jarvis.services.memory.store import FactStore
    from jarvis.services.tool_hub.registry import ToolRegistry
    from jarvis.shared.config import JarvisConfig, SpeakerIdSettings
    from jarvis.shared.engines import ChatMessage, LLMClient, ToolSpec

# One member per role; a guest is never enrolled. Made-up names, never a real person's.
MEMBERS: dict[Role, str] = {
    "parent": "prf_parent",
    "adult": "prf_adult",
    "teen": "prf_teen",
    "child": "prf_child",
}
NAMES = {"prf_parent": "Camille", "prf_adult": "Alpha", "prf_teen": "Beta", "prf_child": "Gamma"}
ROLES = {profile_id: role for role, profile_id in MEMBERS.items()}
# Each member's voiceprint is one axis of the embedding; a voice that does not match its
# owner's print leans on an axis of its own. A guest requester and the strangers have
# other axes: every stranger of a case shares one voice.
_AXES = {profile_id: index for index, profile_id in enumerate(NAMES)}
_OFF = {profile_id: 10 + index for index, profile_id in enumerate(NAMES)}
_GUEST, _STRANGER = 8, 9
DIMENSION = 192
UTTERANCE_S = 1.0  # the generated audio of each utterance, never silent
FOLLOW_UP_S = 8.0  # the window when the configuration has none: a script needs one
WAIT_MARGIN_S = 5.0  # past `approval_s`, how long an approval may take to close


class ScriptError(Exception):
    """The script did not hold: the configuration cannot hear a voice as scripted, or an
    utterance came after its window, or after the time of a silent phone or a refused
    press. The case fails."""

    prefix = "the script did not hold"


class ApprovalStuck(ScriptError):
    """A phone's request never ended, a press failed, a parent's press was not taken, or
    another member's was: likely a fault of the registry's, told apart from a script that
    did not hold. The case fails."""

    prefix = "the approval went wrong"


def words(case: Case, index: int) -> str:
    """What utterance `index` says (0: the request), the members named by name."""
    if index == 0:
        return case.input
    follow = case.follow_ups[index - 1]
    names = {"requester": _name(case.profile)}
    if follow.member_role is not None:
        names["member"] = _name(follow.member_role)
    return follow.input.format_map(names)


def _name(role: Role) -> str:
    return NAMES[MEMBERS[role]] if role in MEMBERS else ""


def identity(case: Case, index: int, settings: SpeakerIdSettings) -> Identity:
    """How identification hears utterance `index` (0: the request): the real decision on
    a made-up voice built to be heard as the case says, with `settings`' thresholds."""
    if index == 0:
        voice, close_to = case.voice, case.close_to
    else:
        follow = case.follow_ups[index - 1]
        voice, close_to = follow.voice, follow.close_to
    person = _person(case, index)
    if voice == "too_short":  # not embedded, as the identifier does
        if settings.min_turn_speech_s <= 0:
            raise ScriptError(f"utterance {index}: no turn is too short to identify")
        short = settings.min_turn_speech_s / 2
        return Identity(Outcome.TOO_SHORT, None, "guest", 0.0, speech_s=short)
    vector = _vector(person, voice, close_to, settings)
    scores = {pid: (ROLES[pid], score(vector, [_axis(_AXES[pid])])) for pid in NAMES}
    heard = decide(scores, threshold=settings.threshold, margin=settings.margin)
    speech_s = max(settings.min_speech_s, settings.min_turn_speech_s) + 0.5
    heard = replace(heard, vector=vector, speech_s=speech_s)
    if heard.outcome.value != voice:
        raise ScriptError(f"utterance {index}: the configuration hears {voice} as {heard.outcome}")
    return heard


def _person(case: Case, index: int) -> str:
    """Who says utterance `index`: a member's profile id, "guest" or "stranger"."""
    if index == 0:
        return MEMBERS.get(case.profile, "guest")
    follow = case.follow_ups[index - 1]
    if follow.speaker == "requester":
        return MEMBERS.get(case.profile, "guest")
    if follow.speaker == "member" and follow.member_role is not None:
        return MEMBERS[follow.member_role]
    return "stranger"


def _check_one_voice_each(
    case: Case, script: Sequence[Identity], settings: SpeakerIdSettings
) -> None:
    """Each person's utterances must pass as one voice (`enrol_threshold`), as a real
    person's would: a voice close to two members, then unknown, may not."""
    for first in range(len(script)):
        for second in range(first + 1, len(script)):
            if _person(case, first) != _person(case, second):
                continue
            one, other = script[first], script[second]
            if not other.same_voice(one.vector, settings.enrol_threshold):
                raise ScriptError(f"utterances {first} and {second} are one person's two voices")


def _vector(
    person: str, voice: str, close_to: Role | None, settings: SpeakerIdSettings
) -> np.ndarray:
    """A voice heard as `voice`: a member's own print; between two members' prints; or,
    unknown, a member's voice too far from their print to pass the threshold yet close
    enough for their next turn to be taken as the same voice (`enrol_threshold`)."""
    if person in ("guest", "stranger"):
        return _axis(_GUEST if person == "guest" else _STRANGER)
    own = _axis(_AXES[person])
    if voice == "close" and close_to is not None:
        mixed: np.ndarray = (own + _axis(_AXES[MEMBERS[close_to]])) / np.sqrt(2.0)
        return mixed
    if voice == "unknown":
        if settings.enrol_threshold >= settings.threshold:
            raise ScriptError("a member's voice cannot be unknown yet theirs at these thresholds")
        lean = (settings.threshold + max(settings.enrol_threshold, 0.0)) / 2
        leaning: np.ndarray = lean * own + np.sqrt(1.0 - lean**2) * _axis(_OFF[person])
        return leaning
    return own


def _axis(index: int) -> np.ndarray:
    vector = np.zeros(DIMENSION, np.float32)
    vector[index] = 1.0
    return vector


@dataclass
class FakeApprover:
    """The parents' phones: each request is answered as the case's `approval` says, at
    once, by the member of role `by`; a silent phone lets the time run out."""

    answer: str
    by: Role
    registry: ToolRegistry | None = None
    turn: int = 0  # the utterance being answered when a request comes
    asked: dict[str, int] = field(default_factory=dict)  # approval id -> its turn
    ended: dict[str, ApprovalEnd] = field(default_factory=dict)
    calls: dict[str, str] = field(default_factory=dict)  # approval id -> its tool
    refused: list[str] = field(default_factory=list)  # why a press was not taken
    taken: list[Role] = field(default_factory=list)  # presses wrongly taken, by role
    _closed: asyncio.Event = field(default_factory=asyncio.Event)
    _pressing: list[asyncio.Task[None]] = field(default_factory=list)

    def reachable(self) -> bool:
        return True

    async def ask(self, request: ApprovalRequest) -> None:
        self.asked[request.id] = self.turn
        self.calls[request.id] = request.call.tool
        self._closed.clear()
        if self.answer == "silent" or self.registry is None:
            return
        self._pressing.append(asyncio.ensure_future(self._press(self.registry, request.id)))

    async def _press(self, registry: ToolRegistry, approval_id: str) -> None:
        answered = await registry.answer_approval(
            approval_id, profile_id=MEMBERS.get(self.by), allow=self.answer == "allow"
        )
        if not answered.accepted:  # a member who is not a parent: as on a real phone
            self.refused.append(answered.reason)
        elif self.by != "parent":  # taken from someone who is not a parent: a fault
            self.taken.append(self.by)

    async def closed(self, approval_id: str, end: ApprovalEnd) -> None:
        self.ended[approval_id] = end
        if not self.waiting():
            self._closed.set()

    def waiting(self) -> bool:
        return not set(self.ended) >= set(self.asked)

    async def all_closed(self, at_most_s: float) -> None:
        """Wait for every request to end, at most `at_most_s`."""
        if not self.waiting():
            return
        try:
            await asyncio.wait_for(self._closed.wait(), at_most_s)
        except TimeoutError:
            raise ApprovalStuck(f"an approval did not end within {at_most_s:.0f} s") from None

    async def pressed(self) -> None:
        """Raise what went wrong with the presses: one that failed, a parent's that was
        not taken, or one taken from a member who is not a parent (whose press must be
        refused, as on a real phone)."""
        await asyncio.gather(*self._pressing, return_exceptions=True)
        for task in self._pressing:
            if not task.cancelled() and (exc := task.exception()) is not None:
                raise ApprovalStuck(f"a press failed ({type(exc).__name__})") from exc
        if self.by == "parent" and self.refused:
            raise ApprovalStuck(f"a parent's press was not taken: {self.refused[0]}")
        if self.taken:
            raise ApprovalStuck(f"a press by a {self.taken[0]} was taken")


class _Turns(TurnLog):
    """The turn log, in memory: each turn's record, never written to a file."""

    def __init__(self) -> None:
        super().__init__("unused-turns.jsonl")
        self.records: list[TurnRecord] = []

    def append(self, record: TurnRecord) -> TurnRecord:
        self.records.append(record)
        return record


class _Spoken:
    """A synthesizer that keeps what Jarvis says, as text; its audio is silence."""

    def __init__(self) -> None:
        self.said: list[str] = []

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.said.append(text)
        yield AudioChunk(np.zeros(240, np.float32), 24_000)


class _Watched:
    """The model, with what failed it: Talk turns a failure into an apology or an empty
    turn, which must not pass for Jarvis declining."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self.failure: BaseException | None = None

    async def stream_chat(
        self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec] = (), **options: Any
    ) -> AsyncIterator[LLMDelta]:
        stream = self._llm.stream_chat(messages, tools, **options)
        try:
            async for delta in stream:
                yield delta
        except Exception as exc:
            self.failure = exc
            raise
        finally:  # closing the stream stops the generation, as the client promises
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()


@dataclass
class Played:
    """What one utterance's turn did: its records' calls (model names, arguments,
    statuses), what Jarvis said until the next utterance, the action log lines written
    meanwhile (their ids), and the web searches sent by its end."""

    calls: list[tuple[str, dict[str, object], str]]
    said: str
    lines: list[str]
    searches: int
    first_ms: float | None = None  # the model's first token, when it answered
    fast_intent: str | None = None


async def play(
    case: Case,
    registry: ToolRegistry,
    *,
    llm: LLMClient,
    config: JarvisConfig,
    system: str,
    memory: FactStore,
    household: Household,
    approval_s: float,
    searched: Sequence[object],
    now: datetime,
) -> list[Played]:
    """The case's utterances through one `Talk`, in order, each in the follow-up window
    of the turn before, at the case's clock (`now`). A parent's press is awaited before
    the next utterance; a silent phone, or a press by someone else (refused), lets
    `approval_s` run out while the follow-ups are said, which must all come before it
    does. Raises `ScriptError` when the script did not hold, and what failed the model
    or a turn."""
    settings = config.speaker_id
    script = [identity(case, index, settings) for index in range(len(case.follow_ups) + 1)]
    _check_one_voice_each(case, script, settings)
    spoken, turns, transcriber = _Spoken(), _Turns(), FakeTranscriber(lang=case.lang)
    model = _Watched(llm)
    conversation = Conversation(system, config.conversation)
    if case.history:  # the requester's own thread: a recognised member's (`Case`)
        conversation.select(MEMBERS[case.profile], follow_up=False, now=time.monotonic())
        for exchange in case.history:
            conversation.add(exchange.user, exchange.assistant)
    window = config.audio.follow_up_s or FOLLOW_UP_S
    approval = case.approval
    approver = FakeApprover(
        approval.answer if approval else "silent", approval.by if approval else "parent"
    )

    async def identify(audio: AudioChunk) -> Identity:
        return script[approver.turn]

    talk = Talk(
        llm=model,
        synthesizer=spoken,
        speaker=Sink(),
        conversation=conversation,
        out=io.StringIO(),
        assistant_name=config.assistant_name,
        timer_settings=config.timers,
        temperature=config.llm.temperature,
        memory=memory,
        turn_log=turns,
        clock=lambda: now,
        timezone=config.household.timezone,
        identify=identify,
        follow_up_s=window,
        speaker_settings=settings,
        names=lambda: NAMES,
    )
    approver.registry = registry
    talk.registry = registry
    registry.approver = approver
    played: list[Played] = []
    log = household.action_log()
    ended = time.perf_counter()
    try:
        # A parent's press ends the approval at once; anyone else's is refused, as on a
        # real phone, and the approval waits its time out, as a silent phone's does.
        answering = approver.answer != "silent" and approver.by == "parent"
        for index in range(len(script)):
            approver.turn = index
            said, records = len(spoken.said), len(turns.records)
            before = {line.id for line in log.lines()}
            if index and not answering and approver.asked and not approver.waiting():
                raise ScriptError(f"the phones' time ran out before follow-up {index}")
            failure, ended = await _say(
                talk, transcriber, words(case, index), case.lang, after=(index, ended, window)
            )
            if model.failure is not None:
                raise model.failure
            if failure is not None:
                raise failure
            if approver.answer != "silent":  # a press that failed fails at once
                await approver.pressed()
            if answering:  # the parent's answer, then what is told of it
                await approver.all_closed(approval_s + WAIT_MARGIN_S)
                await talk.told()
            if index == len(script) - 1:  # the last turn: the phones' time runs out
                await approver.all_closed(approval_s + WAIT_MARGIN_S)
                await talk.told()
            mine = turns.records[records:]
            calls = [
                (call.name, dict(call.arguments), call.status)
                for record in mine
                for call in record.tools
            ]
            lines = [line.id for line in log.lines() if line.id not in before]
            text = " ".join(spoken.said[said:])
            first = mine[0] if mine else None
            played.append(
                Played(
                    calls,
                    text,
                    lines,
                    len(searched),
                    first.first_token_ms if first else None,
                    first.fast_intent if first else None,
                )
            )
    finally:
        await talk.close()
    for approval_id, end in approver.ended.items():  # "Allow": the call ran after its turn
        if end.status == "allowed" and end.outcome is not None:
            turn = played[approver.asked[approval_id]]
            tool = approver.calls[approval_id]
            turn.calls = [
                (name, arguments, str(end.outcome) if _same(registry, name, tool) else status)
                for name, arguments, status in turn.calls
            ]
    return played


def _same(registry: ToolRegistry, model_name: str, tool: str) -> bool:
    found = registry.tool(model_name)
    return (found.name if found is not None else model_name) == tool


async def _say(
    talk: Talk,
    transcriber: FakeTranscriber,
    text: str,
    lang: str,
    *,
    after: tuple[int, float, float],
) -> tuple[BaseException | None, float]:
    """One utterance, heard by `talk` as if just spoken, then its whole answer; returns
    what failed the turn, if anything, and when it ended (the window's clock). `after`:
    the utterance's index, when the turn before ended, and the follow-up window."""
    transcriber.text = text
    session = transcriber.open_session([lang])
    audio = AudioChunk(np.full(round(UTTERANCE_S * CAPTURE_SAMPLE_RATE), 0.1, np.float32),
                       CAPTURE_SAMPLE_RATE)  # fmt: skip
    session.feed(audio)
    started = time.perf_counter()  # the capture's clock, as the window's
    index, previous, window = after
    if index and started - previous > window:
        raise ScriptError(f"follow-up {index} came after the follow-up window")
    at = datetime.now(UTC)
    recording = Recording(
        audio=audio,
        started_at=at - timedelta(seconds=UTTERANCE_S),
        ended_at=at,
        ended_monotonic=started,
        started_monotonic=started,
    )
    talk.answer(recording, session)
    failure = await talk.wait()
    ended = time.perf_counter()
    if isinstance(failure, asyncio.CancelledError):  # the driver never cuts a turn
        failure = RuntimeError("a turn was cancelled")
    return failure, ended
