"""`jarvis eval speakers --live`: the family session (ticket M3-04; M3-10 reuses it).

Each named member says the requests of `locales/<lang>/speaker_session.yaml`, then
optionally a guest (a voice that is not enrolled). Every request is identified as a turn
is, against the members' voiceprints, and only its scores are kept: the profile scores,
the speech heard and who was declared speaking. The audio is dropped once embedded
(AGENTS rule 4).

From the scores, the session gives what the threshold and margin do on real voices:
members recognised, close, missed (a guest) or taken for someone else; guests taken for
a member; the same over a range of thresholds; and the highest score any voice gave
another person's profile, above which nobody is taken for someone else. The results
line has counts and rates only; the details, with profile ids (never names), stay in a
JSON file that is not committed.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from jarvis.evals.speakers import RESULTS
from jarvis.services.household.enrolment import measure, score
from jarvis.services.household.store import EnrolledVoice
from jarvis.services.voice_hub.speakers import Identity, Outcome, decide
from jarvis.shared.config import SpeakerIdSettings
from jarvis.shared.engines import AudioChunk, SpeakerEncoder, VoiceActivityDetector
from jarvis.shared.events import Role
from jarvis.shared.i18n import t

LIVE_RESULTS = RESULTS.with_name("speakers-live.md")
SWEEP = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
UNIDENTIFIED = (Outcome.UNKNOWN, Outcome.UNAVAILABLE)  # a guest, as in production
CLOSEST = 3  # profiles shown after each request, nearest first
GUEST_NAMES = frozenset({"guest", "invité", "invite"})  # a voice that is not enrolled
LIVE_HEADER = (
    "| Date (UTC) | Model | Members | Member turns | Guest turns | Short | Members short "
    "| Threshold | Margin | Correct | Recognised | Close | Missed | Wrong | Guests taken "
    "| Highest other |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- "
    "| --- | --- |\n"
)


@dataclass(frozen=True)
class LiveTurn:
    """One request's scores: who said it (a profile id; None for a guest), the speech
    heard, and each member's profile score."""

    speaker: str | None
    speech_s: float
    scores: dict[str, float]


@dataclass(frozen=True)
class Point:
    """What a threshold does to the session's turns long enough to identify."""

    threshold: float
    member_turns: int
    recognised: int  # the right member
    close: int  # within the margin: a role, no profile
    missed: int  # under the threshold: a guest
    wrong: int  # another member
    guest_turns: int
    guests_taken: int  # a guest taken for a member (recognised or close)


def _score(value: float | None) -> str:
    return f"{value:.2f}" if value is not None and math.isfinite(value) else "n/a"


def _pct(count: int, total: int, digits: int = 1) -> str:
    """A rate, or "n/a" when nothing was measured (no guest in the session, say)."""
    return f"{count / total:.{digits}%}" if total else "n/a"


@dataclass
class LiveRun:
    model: str
    threshold: float
    margin: float
    min_turn_speech_s: float
    members: int
    short: int  # turns under min_turn_speech_s, anyone's: not counted below
    member_short: int  # members' among them: wrong for the exit share (M3-10)
    at_threshold: Point
    sweep: list[Point]
    highest_other: float | None  # the highest score a turn gave a profile not its speaker's
    per_member: dict[str, Point] = field(default_factory=dict)  # at the threshold
    turns: list[LiveTurn] = field(default_factory=list)


def point(
    turns: Sequence[LiveTurn],
    roles: Mapping[str, Role],
    threshold: float,
    margin: float,
) -> Point:
    recognised = close = missed = wrong = members = guests = taken = 0
    for turn in turns:
        scores = {profile: (roles[profile], value) for profile, value in turn.scores.items()}
        identity = decide(scores, threshold=threshold, margin=margin)
        if turn.speaker is None:
            guests += 1
            taken += identity.outcome not in UNIDENTIFIED
            continue
        members += 1
        if identity.outcome is Outcome.CLOSE:
            close += 1
        elif identity.outcome in UNIDENTIFIED:
            missed += 1
        elif identity.profile_id == turn.speaker:
            recognised += 1
        else:
            wrong += 1
    return Point(threshold, members, recognised, close, missed, wrong, guests, taken)


def summarise(
    turns: Sequence[LiveTurn],
    roles: Mapping[str, Role],
    *,
    model: str,
    settings: SpeakerIdSettings,
) -> LiveRun:
    long = [turn for turn in turns if turn.speech_s >= settings.min_turn_speech_s]
    others = [
        value
        for turn in long
        for profile, value in turn.scores.items()
        if profile != turn.speaker and math.isfinite(value)
    ]
    speakers = sorted({turn.speaker for turn in long if turn.speaker is not None})
    return LiveRun(
        model=model,
        threshold=settings.threshold,
        margin=settings.margin,
        min_turn_speech_s=settings.min_turn_speech_s,
        members=len(speakers),
        short=len(turns) - len(long),
        member_short=sum(
            turn.speaker is not None and turn.speech_s < settings.min_turn_speech_s
            for turn in turns
        ),
        at_threshold=point(long, roles, settings.threshold, settings.margin),
        sweep=[point(long, roles, threshold, settings.margin) for threshold in SWEEP],
        highest_other=max(others, default=None),
        per_member={
            speaker: point(
                [turn for turn in long if turn.speaker == speaker],
                roles,
                settings.threshold,
                settings.margin,
            )
            for speaker in speakers
        },
        turns=list(turns),
    )


async def run_session(
    voices: Mapping[str, EnrolledVoice],
    speakers: Sequence[tuple[str | None, str]],
    *,
    settings: SpeakerIdSettings,
    encoder: SpeakerEncoder,
    vad: VoiceActivityDetector,
    vad_threshold: float,
    recordings: AsyncIterator[AudioChunk],
    requests: Sequence[str],
    turns: int,
    how: str,
    lang: str,
    model: str,
    out: TextIO,
) -> LiveRun:
    """Each of `speakers` (profile id, or None for a guest; and the name shown) says
    `turns` requests; returns the session's scores. `model`: the name the results show.
    Every line shown comes from the locales; each recording is dropped once embedded."""

    def say(key: str, **params: object) -> None:
        print(t(key, lang, **params), file=out, flush=True)

    names = {profile: name for profile, name in speakers if profile is not None}
    roles = {profile: voice.role for profile, voice in voices.items()}
    collected: list[LiveTurn] = []
    say("speaker_session.start", count=turns, how=how)
    for profile, name in speakers:
        say("speaker_session.next", name=name, count=turns)
        index = 0
        while index < turns:
            say("speaker_session.say", number=index + 1, count=turns)
            say("speaker_session.request", request=requests[index % len(requests)])
            audio = await anext(recordings)
            measured = measure(audio.samples, vad, vad_threshold)
            vector = await encoder.embed(audio) if measured.speech_s > 0 else None
            del audio  # measured and embedded: nothing here keeps the audio (AGENTS rule 4)
            if vector is None:
                say("speaker_session.not_heard")
                continue
            scores = {
                member: score(vector, list(voice.vectors)) for member, voice in voices.items()
            }
            if measured.speech_s < settings.min_turn_speech_s:
                identity = Identity(Outcome.TOO_SHORT, None, "guest", 0.0)
            else:
                identity = decide(
                    {member: (roles[member], value) for member, value in scores.items()},
                    threshold=settings.threshold,
                    margin=settings.margin,
                )
            _show(identity, names, say)
            _closest(scores, names, say)
            collected.append(LiveTurn(profile, measured.speech_s, scores))
            index += 1
    return summarise(collected, roles, model=model, settings=settings)


def _show(identity: Identity, names: Mapping[str, str], say: Callable[..., None]) -> None:
    shown = f"{identity.confidence:.2f}"
    if identity.outcome is Outcome.RECOGNISED and identity.profile_id is not None:
        # A member not in this session is still recognised: shown by id, never guessed.
        say(
            "speaker_session.recognised",
            name=names.get(identity.profile_id, identity.profile_id),
            score=shown,
        )
    elif identity.outcome is Outcome.CLOSE:
        say("speaker_session.close", score=shown)
    elif identity.outcome is Outcome.TOO_SHORT:
        say("speaker_session.too_short")
    else:
        say("speaker_session.unknown", score=shown)


def _closest(
    scores: Mapping[str, float], names: Mapping[str, str], say: Callable[..., None]
) -> None:
    """The profiles nearest to this voice, best first: whether the speaker's own comes
    first, and how far the others are, before the session's sums (Ben, 2026-12-13)."""
    ranked = sorted(scores.items(), key=lambda item: _rank(item[1]), reverse=True)
    shown = ", ".join(
        f"{names.get(profile, profile)} {_score(value)}" for profile, value in ranked[:CLOSEST]
    )
    if shown:
        say("speaker_session.closest", scores=shown)


def _rank(value: float) -> float:
    return value if math.isfinite(value) else -math.inf


def exit_share(run: LiveRun) -> tuple[int, int]:
    """M3-10's measure: members recognised as themselves, out of every member's request.
    Taken for a guest or someone else is wrong; close (a role, no profile) is not correct;
    a request too short to identify ("qui me parle ?" first) is wrong, reported apart."""
    at = run.at_threshold
    return at.recognised, at.member_turns + run.member_short


def report(run: LiveRun, names: Mapping[str, str]) -> str:
    """The session's results, for the operator (names come from the household)."""
    at = run.at_threshold
    lines = [
        f"{at.member_turns} members' turns ({run.members} members), {at.guest_turns} guests' "
        f"turns, {run.short} too short (under {run.min_turn_speech_s:.1f} s, not counted)",
        f"at {run.threshold:.2f} (margin {run.margin:.2f}): "
        f"recognised {_pct(at.recognised, at.member_turns)}, "
        f"close {_pct(at.close, at.member_turns)}, "
        f"missed {_pct(at.missed, at.member_turns)}, "
        f"wrong {_pct(at.wrong, at.member_turns)}; "
        f"guests taken for a member {_pct(at.guests_taken, at.guest_turns)}",
        f"correct {_pct(*exit_share(run))} of {exit_share(run)[1]} members' requests "
        f"(M3-10: over 95%); not correct: missed {at.missed}, someone else {at.wrong}, "
        f"close {at.close}, too short {run.member_short} (reported apart)",
    ]
    for speaker, found in run.per_member.items():
        own = [
            turn.scores[speaker]
            for turn in run.turns
            if turn.speaker == speaker
            and turn.speech_s >= run.min_turn_speech_s
            and math.isfinite(turn.scores[speaker])
        ]
        lines.append(
            f"  {names.get(speaker, speaker)}: recognised "
            f"{_pct(found.recognised, found.member_turns, 0)} of {found.member_turns}, "
            f"own score median {_score(statistics.median(own) if own else None)}, "
            f"lowest {_score(min(own) if own else None)}"
        )
    lines.append("threshold: recognised / close / missed / wrong; guests taken")
    for found in run.sweep:
        lines.append(
            f"  {found.threshold:.2f}: {_pct(found.recognised, found.member_turns)} / "
            f"{_pct(found.close, found.member_turns)} / "
            f"{_pct(found.missed, found.member_turns)} / "
            f"{_pct(found.wrong, found.member_turns)}; "
            f"{_pct(found.guests_taken, found.guest_turns)}"
        )
    lines.append(
        f"the highest score a voice gave someone else's profile: {_score(run.highest_other)} "
        "(above it, nobody in this session is taken for someone else)"
    )
    return "\n".join(lines)


def save(run: LiveRun, path: Path = LIVE_RESULTS) -> Path:
    """One line of counts and rates (no name, no id); the details, with profile ids, in
    a JSON file beside it that is not committed (`evals/results/*.json`)."""
    if not path.exists():
        path.write_text(
            "# The family session (M3-04)\n\n"
            "`jarvis eval speakers --live`: each member says the requests of "
            "`locales/<lang>/speaker_session.yaml`, identified as a turn is. Only scores are "
            "kept. Rates over the turns long enough to identify, but *Correct* (M3-10): "
            "members recognised as themselves out of every member's request, a too short "
            "one counted wrong (*Members short*). *Highest other*: the highest score a "
            "voice gave someone else's profile.\n\n" + LIVE_HEADER,
            encoding="utf-8",
        )
    elif LIVE_HEADER not in path.read_text("utf-8"):  # a table of an earlier format
        with path.open("a", encoding="utf-8") as file:
            file.write("\n" + LIVE_HEADER)
    now = datetime.now(UTC)
    at = run.at_threshold
    with path.open("a", encoding="utf-8") as file:
        file.write(
            f"| {now:%Y-%m-%dT%H:%M} | {run.model} | {run.members} | {at.member_turns} "
            f"| {at.guest_turns} | {run.short} | {run.member_short} "
            f"| {run.threshold:.2f} | {run.margin:.2f} "
            f"| {_pct(*exit_share(run))} "
            f"| {_pct(at.recognised, at.member_turns)} "
            f"| {_pct(at.close, at.member_turns)} "
            f"| {_pct(at.missed, at.member_turns)} "
            f"| {_pct(at.wrong, at.member_turns)} "
            f"| {_pct(at.guests_taken, at.guest_turns)} "
            f"| {_score(run.highest_other)} |\n"
        )
    details = path.with_name(f"speakers-live-{now:%Y%m%dT%H%M%S}.json")
    data = asdict(run)
    for turn in data["turns"]:  # strict JSON: a damaged score is null, not NaN
        turn["scores"] = {k: v if math.isfinite(v) else None for k, v in turn["scores"].items()}
    details.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    return path
