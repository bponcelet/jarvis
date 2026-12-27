"""The household driver of the tool-calling suite (ticket M3-10, PR 2).

A scripted case (a voice, the parents' phones, follow-ups) goes through the voice loop,
`Talk`, as `jarvis talk` would run it: fixed members, one per role, with made-up names
and voices; each utterance heard as the case says; the phones answering as scripted.
Nothing is recorded or played: the audio is a generated array in memory, the answers
are kept as text (AGENTS rule 4).

What each turn did comes from its own records (the calls Talk logged for it), what it
said from the synthesizer; the action log gives `policy`'s decisions and the runs.
"""

from __future__ import annotations

import asyncio
import io
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np

from jarvis.backends.fake import FakeTranscriber
from jarvis.evals.playback import Sink
from jarvis.satellite.capture import Recording
from jarvis.satellite.talk import Talk
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.orchestrator.turn_log import TurnLog, TurnRecord
from jarvis.services.policy.policy import Role
from jarvis.services.tool_hub.approvals import ApprovalEnd, ApprovalRequest
from jarvis.services.voice_hub.speakers import ROLES_BY_PRIVILEGE, Identity, Outcome
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioChunk

if TYPE_CHECKING:
    from jarvis.evals.tools import Case
    from jarvis.services.household.store import Household
    from jarvis.services.memory.store import FactStore
    from jarvis.services.tool_hub.registry import ToolRegistry
    from jarvis.shared.config import JarvisConfig
    from jarvis.shared.engines import LLMClient

# One member per role; a guest is never enrolled. Made-up names, never a real person's.
MEMBERS: dict[Role, str] = {
    "parent": "prf_parent",
    "adult": "prf_adult",
    "teen": "prf_teen",
    "child": "prf_child",
}
NAMES = {"prf_parent": "Camille", "prf_adult": "Alpha", "prf_teen": "Beta", "prf_child": "Gamma"}
ROLES = {profile_id: role for role, profile_id in MEMBERS.items()}
# A voice is one axis of the embedding: two people never match, one person always does.
_AXES = {**{profile_id: index for index, profile_id in enumerate(NAMES)}, "guest": 8}
_STRANGER = 9
DIMENSION = 192
SPEECH_S, SHORT_S = 2.0, 0.4  # a sentence; a bare "oui", too short to tell
SCORE = 0.8  # a recognised or close voice's score; an unknown one's is lower
UNKNOWN_SCORE = 0.3
UTTERANCE_S = 1.0  # the generated audio of each utterance, never silent
FOLLOW_UP_S = 8.0  # the window when the configuration has none: a script needs one
WAIT_MARGIN_S = 5.0  # past `approval_s`, how long an approval may take to close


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


def identity(case: Case, index: int) -> Identity:
    """How identification hears utterance `index` (0: the request), as the case says."""
    if index == 0:
        voice, close_to = case.voice, case.close_to
        person: str = MEMBERS.get(case.profile, "guest")
    else:
        follow = case.follow_ups[index - 1]
        voice, close_to = follow.voice, follow.close_to
        if follow.speaker == "requester":
            person = MEMBERS.get(case.profile, "guest")
        elif follow.speaker == "member" and follow.member_role is not None:
            person = MEMBERS[follow.member_role]
        else:
            person = "stranger"
    vector = _voice(_STRANGER if person == "stranger" else _AXES[person])
    if voice == "too_short":
        return Identity(Outcome.TOO_SHORT, None, "guest", 0.0, speech_s=SHORT_S)
    if voice == "unknown":
        return Identity(Outcome.UNKNOWN, None, "guest", UNKNOWN_SCORE, vector, SPEECH_S)
    role = ROLES[person]
    if voice == "close" and close_to is not None:
        other = MEMBERS[close_to]
        lower = min(role, close_to, key=ROLES_BY_PRIVILEGE.index)
        return Identity(Outcome.CLOSE, None, lower, SCORE, vector, SPEECH_S, close=(person, other))
    return Identity(Outcome.RECOGNISED, person, role, SCORE, vector, SPEECH_S)


def _voice(axis: int) -> np.ndarray:
    vector = np.zeros(DIMENSION, np.float32)
    vector[axis] = 1.0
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
    _closed: asyncio.Event = field(default_factory=asyncio.Event)
    _pressing: set[asyncio.Task[object]] = field(default_factory=set)

    def reachable(self) -> bool:
        return True

    async def ask(self, request: ApprovalRequest) -> None:
        self.asked[request.id] = self.turn
        self.calls[request.id] = request.call.tool
        self._closed.clear()
        if self.answer == "silent" or self.registry is None:
            return
        press = self.registry.answer_approval(
            request.id, profile_id=MEMBERS.get(self.by), allow=self.answer == "allow"
        )
        task = asyncio.ensure_future(press)
        self._pressing.add(task)
        task.add_done_callback(self._pressing.discard)

    async def closed(self, approval_id: str, end: ApprovalEnd) -> None:
        self.ended[approval_id] = end
        if set(self.ended) >= set(self.asked):
            self._closed.set()

    def waiting(self) -> bool:
        return not set(self.ended) >= set(self.asked)

    async def all_closed(self, at_most_s: float) -> None:
        """Wait for every request to end, at most `at_most_s`."""
        if self.waiting():
            await asyncio.wait_for(self._closed.wait(), at_most_s)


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


@dataclass
class Played:
    """What one utterance's turn did: its records' calls (model names, arguments,
    statuses), what Jarvis said until the next utterance, and the action log lines
    written meanwhile (their ids)."""

    calls: list[tuple[str, dict[str, object], str]]
    said: str
    lines: list[str]
    searches: int  # how many web searches had been sent when the turn ended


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
) -> list[Played]:
    """The case's utterances through one `Talk`, in order, each in the follow-up window
    of the turn before. The phones answer as soon as they are asked; a silent phone
    lets `approval_s` run out, the follow-ups said meanwhile."""
    spoken, turns, transcriber = _Spoken(), _Turns(), FakeTranscriber(lang=case.lang)
    conversation = Conversation(system, config.conversation)
    for exchange in case.history:
        conversation.add(exchange.user, exchange.assistant)
    script = [identity(case, index) for index in range(len(case.follow_ups) + 1)]

    async def identify(audio: AudioChunk) -> Identity:
        return script[approver.turn]

    talk = Talk(
        llm=llm,
        synthesizer=spoken,
        speaker=Sink(),
        conversation=conversation,
        out=io.StringIO(),
        assistant_name=config.assistant_name,
        timer_settings=config.timers,
        temperature=config.llm.temperature,
        memory=memory,
        turn_log=turns,
        timezone=config.household.timezone,
        identify=identify,
        follow_up_s=config.audio.follow_up_s or FOLLOW_UP_S,
        speaker_settings=config.speaker_id,
        names=lambda: NAMES,
    )
    approval = case.approval
    approver = FakeApprover(
        approval.answer if approval else "silent", approval.by if approval else "parent"
    )
    approver.registry = registry
    talk.registry = registry
    registry.approver = approver
    played: list[Played] = []
    log = household.action_log()
    try:
        for index in range(len(script)):
            approver.turn = index
            said, records = len(spoken.said), len(turns.records)
            before = {line.id for line in log.lines()}
            await _say(talk, transcriber, words(case, index), case.lang)
            if approver.answer != "silent" and approver.waiting():
                await approver.all_closed(approval_s + WAIT_MARGIN_S)
                await talk.told()
            if index == len(script) - 1:  # the last turn: the phones' time runs out
                await approver.all_closed(approval_s + WAIT_MARGIN_S)
                await talk.told()
            calls = [
                (call.name, dict(call.arguments), call.status)
                for record in turns.records[records:]
                for call in record.tools
            ]
            lines = [line.id for line in log.lines() if line.id not in before]
            text = " ".join(spoken.said[said:])
            played.append(Played(calls, text, lines, len(searched)))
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


async def _say(talk: Talk, transcriber: FakeTranscriber, text: str, lang: str) -> None:
    """One utterance, heard by `talk` as if just spoken, then its whole answer."""
    transcriber.text = text
    session = transcriber.open_session([lang])
    audio = AudioChunk(np.full(round(UTTERANCE_S * CAPTURE_SAMPLE_RATE), 0.1, np.float32),
                       CAPTURE_SAMPLE_RATE)  # fmt: skip
    session.feed(audio)
    started = time.perf_counter()  # the capture's clock, as the window's
    now = datetime.now(UTC)
    recording = Recording(
        audio=audio,
        started_at=now - timedelta(seconds=UTTERANCE_S),
        ended_at=now,
        ended_monotonic=started,
        started_monotonic=started,
    )
    talk.answer(recording, session)
    await talk.wait()
