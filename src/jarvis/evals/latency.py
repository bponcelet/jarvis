"""The latency suite (ticket M1-03): each stage of 50 typical requests, without a microphone.

Each request is synthesized in memory, resampled to the capture rate, then fed to the
transcriber in 20 ms pieces at the pace of speech, as the microphone would: the
incremental transcription works as in `jarvis talk`. The end of the audio stands for
the key release. The turn then runs through the real voice loop (`Talk`): fast paths,
the model, tools, sentences and speech synthesis. Answers are consumed, not played, so
"first audio" is when the first sound is ready for the speaker.

Every request starts afresh (conversation, timers, memory), in the tool suite's fixed
world for the weather: the internet's time is not measured. The warm-up requests come
first and are not counted; a pause separates requests, as a person would.

The GPU's power state is sampled during the warm-up: a laptop in its quiet profile
skews every timing (getting-started, section 7). Audio never leaves memory (AGENTS
rule 4). Messages here are for the operator (English).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import statistics
import tempfile
import time
from collections.abc import AsyncIterable, Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from jarvis.backends.power import GpuState
from jarvis.evals.tools import BRUSSELS, RESULTS, fingerprint, fixed_world
from jarvis.evals.world import EvalPlugins
from jarvis.satellite.capture import Recording
from jarvis.satellite.talk import Talk
from jarvis.services.fast_intents.stop import is_stop, is_stop_all
from jarvis.services.household.store import Household
from jarvis.services.memory.personality import system_prompt
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.tool_hub.control import HALT
from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioChunk,
    Embedder,
    LLMClient,
    Synthesizer,
    ToolCallRequest,
    Transcriber,
    Transcript,
    TranscriptionSession,
)
from jarvis.shared.resample import resample
from jarvis.shared.spoken import spoken_form

REQUESTS = Path("evals/latency/fr.jsonl")
SUMMARY = RESULTS / "latency.md"
KINDS = ("question", "fast", "tool")
STAGES = ("transcript", "first_token", "first_sentence", "first_audio")
# End of speech to first audio (technical spec, section 5).
TARGETS_MS = {"question": 1800, "fast": 1000, "tool": 4000}
HOLDING_MS = 1000  # a tool slower than this calls for a holding phrase (spec, section 5)
GRAMMAR_OVER_MEMORY_MS = 50  # timers and time may be this much slower than memory (M2-04)
CHUNK_S = 0.02  # what the microphone hands over at a time
PAUSE_S = 1.0  # between two requests: the transcriber's final pass comes after idle
MIN_BUSY_WATTS = 60.0  # a GPU generating at full speed draws about 100 W on the laptop
GPU_SAMPLE_S = 0.2

Kind = Literal["warm_up", "question", "fast", "tool"]
Sleep = Callable[[float], Awaitable[None]]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Kind
    input: str
    lang: str = "fr"
    memory: list[str] = []  # facts known before the request ("Oublie..." needs one)
    lists: dict[str, list[str]] = {}  # the household's lists before it ("Lis-moi…", M2-05)


class RequestError(ValueError):
    """A line of the requests file that is not a valid request."""


def load_requests(path: Path = REQUESTS) -> list[Request]:
    requests = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            requests.append(Request.model_validate_json(line))
        except ValidationError as exc:
            raise RequestError(f"{path}:{number}: {exc}") from exc
    return requests


@dataclass
class Measure:
    """Milliseconds from the end of speech; None when the stage was not reached."""

    kind: str
    input: str
    heard: str
    answer: str
    transcript_ms: float | None = None
    first_token_ms: float | None = None
    first_sentence_ms: float | None = None
    first_audio_ms: float | None = None
    # Fast requests: "stop", "memory" (the fast path before M2-04) or "grammar" (M2-04).
    group: str = ""
    # Each tool call of the turn: its tool and how long it took, in ms (M2-08). Over 1 s,
    # Jarvis should say a holding phrase (technical spec, section 5).
    tools: list[tuple[str, float]] = field(default_factory=list)

    def stage(self, name: str) -> float | None:
        value: float | None = getattr(self, f"{name}_ms")
        return value


class _Sink:
    """Consumes the answer as fast as it is synthesized, without a sound card."""

    async def play(self, chunks: AsyncIterable[AudioChunk]) -> bool:
        async for _chunk in chunks:
            pass
        return True

    def stop(self) -> None:
        pass


class _Heard:
    """A transcription session that keeps what it heard."""

    def __init__(self, session: TranscriptionSession) -> None:
        self._session = session
        self.text = ""

    def feed(self, audio: AudioChunk) -> None:
        self._session.feed(audio)

    def partial(self) -> str:
        return self._session.partial()

    async def finish(self) -> Transcript:
        transcript = await self._session.finish()
        self.text = transcript.text
        return transcript

    async def cancel(self) -> None:
        await self._session.cancel()


@dataclass
class Suite:
    config: JarvisConfig
    llm: LLMClient
    transcriber: Transcriber
    synthesizer: Synthesizer
    core: str
    sleep: Sleep = asyncio.sleep
    embedder: Embedder | None = None  # chooses the tools of a turn (M2-01)
    in_process: bool = False  # unit tests: no plugin process (M2-02)
    plugins: EvalPlugins = field(init=False)

    def __post_init__(self) -> None:
        self.config = self.config.model_copy(update={"household": BRUSSELS})
        # Every plugin in its own process, the timers and the memory too: the suite
        # measures what crossing a process costs (M2-02, M2-03).
        self.plugins = EvalPlugins(self.config, in_process=self.in_process, set_by_case=frozenset())

    async def speak(self, request: Request) -> AudioChunk:
        """The request as a person would say it, at the capture rate, in memory."""
        pieces = []
        rate = CAPTURE_SAMPLE_RATE
        stream = self.synthesizer.synthesize(spoken_form(request.input, request.lang), request.lang)
        async for chunk in stream:
            rate = chunk.sample_rate
            pieces.append(chunk.samples)
        samples = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        return resample(AudioChunk(samples.astype(np.float32), rate), CAPTURE_SAMPLE_RATE)

    async def replay(self, request: Request, audio: AudioChunk) -> Measure:
        with contextlib.ExitStack() as owned:  # closed whatever fails, in reverse order
            # "Stop everything" writes the pause (M3-07): in a household of the request's
            # own, so that the next request is not paused.
            folder = owned.enter_context(
                tempfile.TemporaryDirectory(prefix="jarvis-latency-", ignore_cleanup_errors=True)
            )
            household, _ = Household.open(f"sqlite:///{Path(folder, 'household.db').as_posix()}")
            owned.callback(household.close)
            memory = self.plugins.memory()  # the memory plugin's file, as in `jarvis talk`
            owned.callback(memory.close)
            conversation, talk, session, calls = await self._turn(request, audio, memory, household)
        measure = Measure(request.kind, request.input, session.text, conversation.last_answer())
        measure.tools = calls
        if request.kind == "fast":
            measure.group = fast_group(request, self.config.assistant_name)
        if talk.timings:
            (timings,) = talk.timings
            measure.transcript_ms = timings.transcript
            measure.first_token_ms = timings.first_token
            measure.first_sentence_ms = timings.first_sentence
            measure.first_audio_ms = timings.first_audio
        return measure

    async def _turn(
        self, request: Request, audio: AudioChunk, memory: FactStore, household: Household
    ) -> tuple[Conversation, Talk, _Heard, list[tuple[str, float]]]:
        """One request through the voice loop: its conversation, its loop, what was heard
        and its calls."""
        for fact in request.memory:
            memory.add(fact, request.lang)
        # Written once the registry says what Jarvis can do; history as `jarvis talk` keeps it.
        conversation = Conversation("", self.config.conversation)
        talk = Talk(
            llm=self.llm,
            synthesizer=self.synthesizer,
            speaker=_Sink(),
            conversation=conversation,
            out=io.StringIO(),
            assistant_name=self.config.assistant_name,
            timer_settings=self.config.timers,
            temperature=self.config.llm.temperature,
            memory=memory,
            timezone=self.config.household.timezone,  # as `jarvis talk` (M1-12)
        )
        await self.plugins.open()
        talk.registry = self.plugins.registry(
            fixed_world(),
            timers=None,  # the timers plugin's own (M2-03)
            memory=memory,
            embedder=self.embedder,
            max_per_turn=self.config.tools.max_per_turn,
            pause=household,
        )
        calls: list[tuple[str, float]] = []
        session = _Heard(self.transcriber.open_session([request.lang]))
        try:
            conversation.system = system_prompt(  # as `jarvis talk` (M1-15)
                self.core,
                self.config.assistant_name,
                request.lang,
                capabilities=talk.registry.capabilities(None, request.lang),
            )
            await self.plugins.fill_lists(talk.registry, request.lists, request.lang)
            calls = _time_calls(talk.registry)  # the turn's calls, not the suite's own
            recording = await self._say(audio, session)
            talk.answer(recording, session)
            await talk.wait()
        finally:
            await talk.close()
            if talk.registry is not None:
                vars(talk.registry).pop("run", None)  # the reset is not the turn's
                vars(talk.registry).pop("stop_everything", None)
                await self.plugins.reset(talk.registry)
                await talk.registry.aclose()
        return conversation, talk, session, calls

    async def _say(self, audio: AudioChunk, session: _Heard) -> Recording:
        """Feed the audio at the pace of speech; returns it as a released recording."""
        step = round(CHUNK_S * CAPTURE_SAMPLE_RATE)
        started_at, started = datetime.now(UTC), time.perf_counter()
        for index, start in enumerate(range(0, len(audio.samples), step)):
            session.feed(AudioChunk(audio.samples[start : start + step], CAPTURE_SAMPLE_RATE))
            session.partial()
            due = started + (index + 1) * CHUNK_S
            await self.sleep(min(CHUNK_S, max(0.0, due - time.perf_counter())))
        ended = time.perf_counter()
        return Recording(
            audio=audio,
            started_at=started_at,
            ended_at=started_at + timedelta(seconds=ended - started),
            ended_monotonic=ended,
            started_monotonic=started,
        )


def _time_calls(registry: ToolRegistry) -> list[tuple[str, float]]:
    """Time every tool call `registry` runs, from the request to its outcome (M2-08);
    "stop everything" (M3-07) too, which does not go through `run`."""
    calls: list[tuple[str, float]] = []
    run = registry.run
    stop_everything = registry.stop_everything

    async def timed(request: ToolCallRequest, **context: Any) -> tuple[Any, ToolOutcome]:
        started = time.perf_counter()
        try:
            return await run(request, **context)
        finally:
            calls.append((request.name, (time.perf_counter() - started) * 1000))

    async def halting(**context: Any) -> ToolOutcome | None:
        started = time.perf_counter()
        try:
            return await stop_everything(**context)
        finally:
            calls.append((HALT.replace(".", "_"), (time.perf_counter() - started) * 1000))

    registry.run = timed  # type: ignore[method-assign]
    registry.stop_everything = halting  # type: ignore[method-assign]
    return calls


def slow_tools(run: LatencyRun, over_ms: float = HOLDING_MS) -> dict[str, tuple[int, int, float]]:
    """The tools that took over `over_ms` at least once: (slow calls, calls, max ms)."""
    times: dict[str, list[float]] = {}
    for measure in run.measures:
        for name, ms in measure.tools:
            times.setdefault(name, []).append(ms)
    return {
        name: (sum(ms > over_ms for ms in values), len(values), max(values))
        for name, values in sorted(times.items())
        if max(values) > over_ms
    }


def tool_times(run: LatencyRun) -> dict[str, tuple[float, float, int]]:
    """Each tool's median and slowest call in ms, and how many calls."""
    times: dict[str, list[float]] = {}
    for measure in run.measures:
        for name, ms in measure.tools:
            times.setdefault(name, []).append(ms)
    return {
        name: (statistics.median(values), max(values), len(values))
        for name, values in sorted(times.items())
    }


@dataclass
class LatencyRun:
    model: str
    stt_model: str
    voice: str
    started_at: str
    requests: str  # hash of the requests file
    duration_s: float
    measures: list[Measure]
    power_scheme: str | None = None
    gpu: dict[str, Any] | None = None  # the busiest sample during the warm-up
    gpu_limit_w: float | None = None  # the lowest power limit the GPU enforced in the run
    warnings: list[str] = field(default_factory=list)

    def stats(self) -> dict[str, dict[str, dict[str, float | int | None]]]:
        stats: dict[str, dict[str, dict[str, float | int | None]]] = {}
        for kind in KINDS:
            measures = [m for m in self.measures if m.kind == kind]
            stats[kind] = {}
            for stage in STAGES:
                values = [v for m in measures if (v := m.stage(stage)) is not None]
                stats[kind][stage] = {
                    "median": round(statistics.median(values), 1) if values else None,
                    "p90": round(percentile(values, 0.9), 1) if values else None,
                    "n": len(values),
                }
        return stats

    def to_json(self) -> dict[str, Any]:
        meta = {key: value for key, value in asdict(self).items() if key != "measures"}
        return meta | {"stats": self.stats(), "measures": [asdict(m) for m in self.measures]}


def fast_group(request: Request, assistant_name: str) -> str:
    """Which fast path a request takes: "halt" ("stop everything", M3-07), "stop",
    "memory" or "grammar"."""
    if is_stop_all(request.input, request.lang, assistant_name):
        return "halt"
    if is_stop(request.input, request.lang, assistant_name):
        return "stop"
    return "memory" if request.memory else "grammar"


def grammar_versus_memory(run: LatencyRun) -> tuple[float, float] | None:
    """Median time to the first sentence of the timers and the time (M2-04), and of the
    memory requests, the fast path before it; None without both.

    The stops are no reference: nothing rings in the suite, so they say nothing. The first
    sentence, not the first audio: the confirmations differ in length, which synthesis
    turns into time that is not the fast path's (review of M2-04)."""
    ready = [m for m in run.measures if m.kind == "fast" and m.first_sentence_ms is not None]
    grammar = [m.first_sentence_ms for m in ready if m.group == "grammar" and m.first_sentence_ms]
    memory = [m.first_sentence_ms for m in ready if m.group == "memory" and m.first_sentence_ms]
    if not grammar or not memory:
        return None
    return statistics.median(grammar), statistics.median(memory)


def percentile(values: Sequence[float], share: float) -> float:
    """Nearest rank: the smallest value with at least `share` of the values at or below it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def machine_warnings(
    scheme: str | None, gpu: GpuState | None, limit_w: float | None = None
) -> list[str]:
    """Why the timings may not be valid, for the operator.

    `gpu`: the busiest sample while warming up; `limit_w`: the lowest power limit the GPU
    enforced during the run (the dev laptop dropped to 33 W in "Turbo", on mains).
    """
    warnings = []
    if scheme is not None and "silent" in scheme.casefold():
        warnings.append(
            f"the power scheme is {scheme}: it caps the GPU; switch to Performance or Turbo"
        )
    if gpu is not None and gpu.power_w < MIN_BUSY_WATTS:
        warnings.append(
            f"the GPU drew at most {gpu.power_w:.0f} W ({gpu.pstate}) while generating, "
            f"under {MIN_BUSY_WATTS:.0f} W: check the power profile and the mains"
        )
    if limit_w is not None and limit_w < MIN_BUSY_WATTS:
        warnings.append(
            f"the GPU was limited to {limit_w:.0f} W: the timings are not valid; check the "
            "laptop's power profile (Armoury Crate) and run again"
        )
    return warnings


def asks_the_model(measure: Measure) -> bool:
    """A request heard by transcription that the model must answer: not the fast path,
    which needs no model; a request not heard has its own mark ("x")."""
    return measure.kind != "fast" and measure.transcript_ms is not None


def unanswered(measure: Measure) -> bool:
    """Heard, for the model, and nothing said: the model's server was down, or it gave no
    text (on 2026-12-11 a whole run went by without a word from it, unnoticed)."""
    return asks_the_model(measure) and measure.first_token_ms is None


def answer_warnings(measures: Sequence[Measure]) -> list[str]:
    asked = [m for m in measures if asks_the_model(m)]
    silent = [m for m in asked if unanswered(m)]
    if not silent:
        return []
    return [
        f"{len(silent)} of {len(asked)} requests got no answer from the model (is its "
        "server running?): the medians leave them out, and their kinds get no verdict; "
        "the run is not saved"
    ]


class _GpuWatch:
    """The busiest sample while warming up, and the lowest power limit of the whole run."""

    def __init__(self, sample: Callable[[], GpuState | None]) -> None:
        self.sample = sample
        self.warming = True
        self.busiest: GpuState | None = None
        self.lowest_limit_w: float | None = None

    def keep(self, state: GpuState | None) -> None:
        if state is None:
            return
        if self.warming and (self.busiest is None or state.power_w > self.busiest.power_w):
            self.busiest = state
        limit = state.power_limit_w
        if limit is not None and (self.lowest_limit_w is None or limit < self.lowest_limit_w):
            self.lowest_limit_w = limit

    async def watch(self) -> None:
        while True:
            self.keep(await asyncio.to_thread(self.sample))
            await asyncio.sleep(GPU_SAMPLE_S)


async def run_suite(
    suite: Suite,
    requests: Sequence[Request],
    *,
    requests_text: str,
    sample_gpu: Callable[[], GpuState | None] = lambda: None,
    scheme: str | None = None,
    progress: Callable[[Measure], None] = lambda measure: None,
) -> LatencyRun:
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    audio = [await suite.speak(request) for request in requests]  # before any timing
    began = time.perf_counter()
    gpu = _GpuWatch(sample_gpu)
    watcher = asyncio.create_task(gpu.watch())
    measures = []
    try:
        for request, spoken in zip(requests, audio, strict=True):
            if request.kind == "warm_up":
                gpu.keep(sample_gpu())
            else:
                gpu.warming = False
            await suite.sleep(PAUSE_S)
            measure = await suite.replay(request, spoken)
            if request.kind != "warm_up":
                measures.append(measure)
                progress(measure)
        gpu.keep(sample_gpu())
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        await suite.plugins.aclose()
    return LatencyRun(
        model=suite.config.llm.model,
        stt_model=suite.config.stt.model,
        voice=suite.config.tts.voice or "default",
        started_at=started_at,
        requests=fingerprint(requests_text),
        duration_s=round(time.perf_counter() - began, 1),
        measures=measures,
        power_scheme=scheme,
        gpu=asdict(gpu.busiest) if gpu.busiest is not None else None,
        gpu_limit_w=gpu.lowest_limit_w,
        warnings=[
            *machine_warnings(scheme, gpu.busiest, gpu.lowest_limit_w),
            *answer_warnings(measures),
        ],
    )


def _ms(value: float | int | None) -> str:
    return f"{value:.0f}" if value is not None else "-"


def report(run: LatencyRun) -> str:
    gpu = run.gpu
    machine = (
        f"GPU {gpu['pstate']} {gpu['power_w']:.0f} W {gpu['clock_mhz']:.0f} MHz while warming up"
        if gpu is not None
        else "GPU state unknown"
    )
    if run.gpu_limit_w is not None:
        machine += f", lowest power limit {run.gpu_limit_w:.0f} W"
    lines = [
        f"{run.model}, {run.stt_model}, {run.voice}: {len(run.measures)} requests "
        f"in {run.duration_s:.0f} s; power scheme {run.power_scheme or 'unknown'}, {machine}",
        "median / p90 (ms) from the end of speech:",
        f"  {'kind':<9} {'transcript':>12} {'first token':>12} {'first sentence':>15} "
        f"{'first audio':>12}",
    ]
    stats = run.stats()
    for kind in KINDS:
        cells = [f"{_ms(s['median'])} / {_ms(s['p90'])}" for s in stats[kind].values()]
        lines.append(f"  {kind:<9} {cells[0]:>12} {cells[1]:>12} {cells[2]:>15} {cells[3]:>12}")
    silent = {m.kind for m in run.measures if unanswered(m)}
    for kind in KINDS:
        median = stats[kind]["first_audio"]["median"]
        if median is None or kind in silent:  # a verdict on the requests left: misleading
            continue
        verdict = "met" if median < TARGETS_MS[kind] else "not met"
        lines.append(
            f"{kind}: first audio {_ms(median)} ms, target {TARGETS_MS[kind]} ms: {verdict}"
        )
    if (versus := grammar_versus_memory(run)) is not None:
        grammar, memory = versus
        verdict = "met" if grammar - memory <= GRAMMAR_OVER_MEMORY_MS else "not met"
        lines.append(
            f"fast, timers, time and lists: first sentence {_ms(grammar)} ms, memory {_ms(memory)} "
            f"ms ({grammar - memory:+.0f} ms; M2-04 allows {GRAMMAR_OVER_MEMORY_MS}): {verdict}"
        )
    times = tool_times(run)
    if times:
        lines.append("tool calls, median / slowest (ms):")
        lines += [
            f"  {name:<16} {_ms(median)} / {_ms(slowest)} ({count})"
            for name, (median, slowest, count) in times.items()
        ]
        slow = slow_tools(run)
        lines.append(
            "over 1 s, for the holding phrase: "
            + (
                ", ".join(f"{name} ({n} of {total})" for name, (n, total, _) in slow.items())
                or "none"
            )
        )
    unheard = [m.input for m in run.measures if m.transcript_ms is None]
    misheard = [
        f"{m.input!r} heard as {m.heard!r}"
        for m in run.measures
        if m.transcript_ms is not None and _words(m.heard) != _words(m.input)
    ]
    lines += [f"- not heard: {text!r}" for text in unheard]
    lines += [f"- {line}" for line in misheard]
    lines += [f"WARNING: {warning}" for warning in run.warnings]
    return "\n".join(lines)


def _words(text: str) -> list[str]:
    return [w for w in "".join(c if c.isalnum() else " " for c in text.casefold()).split()]


SUMMARY_HEADER = """# Latency suite: results

One line per run of `uv run jarvis eval latency` (ticket M1-03). Each cell is the median /
90th percentile in milliseconds from the end of speech, over the requests of that kind.
The full results stay in the JSON files next to this one, which are not committed.
Targets for the first audio (technical spec, section 5): question 1,800 ms, fast path
1,000 ms, with a tool 4,000 ms. "GPU" is the busiest sample during the warm-up, then the
lowest power limit the GPU enforced during the run: under 60 W, the timings are not valid.

| Started (UTC) | Model | STT | Transcript | Question, first audio | Fast, first audio | Tool, first audio | Question, first sentence | Duration | Scheme | GPU | Requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
"""  # noqa: E501


def save(run: LatencyRun, folder: Path = RESULTS) -> Path:
    """The full results (local, ignored by git) and one line in the committed summary."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = run.started_at.replace(":", "").replace("-", "")[:13]
    path = folder / f"latency-{stamp}-{run.model.replace(':', '_').replace('/', '_')}.json"
    path.write_text(json.dumps(run.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
    summary = folder / SUMMARY.name
    if not summary.exists():
        summary.write_text(SUMMARY_HEADER, encoding="utf-8", newline="\n")
    stats = run.stats()

    def cell(kind: str, stage: str) -> str:
        values = stats[kind][stage]
        return f"{_ms(values['median'])} / {_ms(values['p90'])}"

    transcripts = [m.transcript_ms for m in run.measures if m.transcript_ms is not None]
    transcript = (
        f"{_ms(statistics.median(transcripts))} / {_ms(percentile(transcripts, 0.9))}"
        if transcripts
        else "- / -"
    )
    gpu = f"{run.gpu['power_w']:.0f} W {run.gpu['pstate']}" if run.gpu is not None else "-"
    if run.gpu_limit_w is not None:
        gpu += f", limit {run.gpu_limit_w:.0f} W"
    line = (
        f"| {run.started_at[:16]} | {run.model} | {run.stt_model} | {transcript} "
        f"| {cell('question', 'first_audio')} | {cell('fast', 'first_audio')} "
        f"| {cell('tool', 'first_audio')} | {cell('question', 'first_sentence')} "
        f"| {run.duration_s:.0f} s | {run.power_scheme or '-'} | {gpu} | {run.requests} |\n"
    )
    with summary.open("a", encoding="utf-8", newline="\n") as file:
        file.write(line)
    return path
