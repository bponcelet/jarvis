"""The latency suite (ticket M1-03), with scripted engines: no GPU, no network, no waiting."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from jarvis.backends.fake import FakeLLM, FakeSpeakerEncoder, FakeVoiceActivityDetector
from jarvis.backends.power import GpuState
from jarvis.evals import latency, world
from jarvis.evals.latency import LatencyRun, Measure, Request, Suite
from jarvis.services.memory.personality import load_core
from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.buffered_session import BufferedSession
from jarvis.shared.config import load_config
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioChunk,
    EngineUnavailableError,
    LLMClient,
    LLMDelta,
    ToolCallRequest,
    Transcript,
    require_capture_rate,
)
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

CONFIG = load_config(Path("config/dev-laptop.yaml"))
CORE = load_core(CONFIG.personality.core_path)


class ToneSynthesizer:
    """50 ms of a quiet tone per word, at Kokoro's 24 kHz: speech that is not silence."""

    sample_rate = 24_000

    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.spoken.append(text)
        for _word in text.split():
            yield AudioChunk(np.full(self.sample_rate // 20, 0.1, np.float32), self.sample_rate)


class ScriptedTranscriber:
    """Hears the given texts in order, one per utterance; records the audio lengths."""

    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = list(texts)
        self.durations: list[float] = []

    def open_session(self, languages: Sequence[str]) -> BufferedSession:
        return BufferedSession(self, languages)

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        require_capture_rate(audio)
        self.durations.append(audio.duration_s)
        text = self.texts.pop(0)
        return Transcript(text=text, lang="fr", confidence=1.0, duration_s=audio.duration_s)


class Sleeps:
    """Records each wait instead of waiting."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


REQUESTS = [
    Request(kind="warm_up", input="Bonjour Jarvis."),
    Request(kind="question", input="Quelle est la capitale de la Belgique ?"),
    Request(kind="fast", input="Stop."),
    Request(
        kind="fast", input="Oublie le nom de mon chat.", memory=["votre chat s'appelle Moustache"]
    ),
]


def suite(texts: Sequence[str], sleeps: Sleeps, llm: LLMClient | None = None) -> Suite:
    return Suite(
        CONFIG,
        llm or FakeLLM("Bruxelles. C'est la capitale."),
        ScriptedTranscriber(texts),
        ToneSynthesizer(),
        CORE,
        sleep=sleeps,
        in_process=True,
    )


def test_the_requests_file_holds_60_measured_requests_of_each_kind() -> None:
    requests = latency.load_requests()
    measured = [request for request in requests if request.kind != "warm_up"]
    kinds = {kind: sum(r.kind == kind for r in measured) for kind in latency.KINDS}
    # M2-08: alarms, reminders, lists through the model and the web search join the 50.
    # M3-07: "stop everything" twice, with and without the name ("Arrête tout." alone is
    # heard "Arrêtez-vous !" in the synthesized voice).
    assert len(measured) == 60 and kinds == {"question": 20, "fast": 24, "tool": 16}
    halts = [r.input for r in measured if latency.fast_group(r, "Jarvis") == "halt"]
    assert halts == ["Jarvis, arrête tout.", "On arrête tout."]
    assert requests[0].kind == "warm_up"  # the warm-up comes first, then never again
    assert all(r.kind == "warm_up" for r in requests[: len(requests) - len(measured)])
    inputs = [request.input for request in requests]
    assert len(inputs) == len(set(inputs))


def test_a_bad_request_is_named_with_its_line(tmp_path: Path) -> None:
    path = tmp_path / "fr.jsonl"
    path.write_text('{"kind": "question", "input": "Bonjour"}\n{"kind": "chat"}\n', "utf-8")
    with pytest.raises(latency.RequestError, match=r"fr\.jsonl:2"):
        latency.load_requests(path)


async def test_each_request_is_spoken_in_real_time_then_answered() -> None:
    sleeps = Sleeps()
    texts = [r.input for r in REQUESTS]
    run = await latency.run_suite(suite(texts, sleeps), REQUESTS, requests_text="x")

    # The warm-up is not measured; the others keep their order.
    assert [m.input for m in run.measures] == [r.input for r in REQUESTS[1:]]
    question, stop, forget = run.measures
    assert question.heard == "Quelle est la capitale de la Belgique ?"
    assert question.answer == "Bruxelles. C'est la capitale."
    stages = [question.transcript_ms, question.first_token_ms, question.first_sentence_ms]
    assert all(ms is not None for ms in [*stages, question.first_audio_ms])
    assert stages == sorted(stages)
    # "Stop." with nothing ringing: heard and decided, nothing to say.
    assert stop.transcript_ms is not None and stop.first_audio_ms is None
    # The fast path forgets without the model and says so.
    assert forget.first_token_ms is not None and forget.first_audio_ms is not None
    assert "Moustache" in forget.answer
    # Its tool call is timed, for the holding phrase (M2-08); "stop" calls none.
    assert [name for name, _ in forget.tools] == ["memory_forget"] and stop.tools == []
    assert forget.tools[0][1] >= 0
    # Audio in 20 ms pieces at the capture rate, paced like speech, then a pause.
    assert latency.CHUNK_S in sleeps.waits or any(0 < w <= latency.CHUNK_S for w in sleeps.waits)
    assert sleeps.waits.count(latency.PAUSE_S) == len(REQUESTS)


async def test_only_the_turn_s_tool_calls_are_timed_not_the_lists_set_up_before() -> None:
    # Review of M2-08: the suite's own `list_add` calls were counted as the turn's.
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="fast", input="Lis-moi la liste de courses.", lists={"courses": ["lait"]}),
    ]
    measured = suite([r.input for r in requests], Sleeps())
    reset = measured.plugins.reset

    async def reset_with_a_call(registry: ToolRegistry) -> None:  # as out of process
        await world._call(registry, "timer_list", {"label": "all"})
        await reset(registry)

    measured.plugins.reset = reset_with_a_call  # type: ignore[method-assign]
    run = await latency.run_suite(measured, requests, requests_text="x")
    (read,) = run.measures
    assert [name for name, _ in read.tools] == ["list_read"] and "lait" in read.answer


async def test_stop_everything_is_measured_and_pauses_only_its_own_request() -> None:
    # M3-07: the real halt runs, the pause written in a household of its own per request;
    # the next request is not paused (it asks the model and is answered).
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="fast", input="Arrête tout."),
        Request(kind="fast", input="Arrête tout."),
        Request(kind="question", input="Quelle est la capitale de la Belgique ?"),
    ]
    tested = suite([r.input for r in requests], Sleeps())
    run = await latency.run_suite(tested, requests, requests_text="x")
    first, second, question = run.measures
    for halt in (first, second):
        assert halt.group == "halt" and halt.first_token_ms is None  # never the model
        assert halt.first_sentence_ms is not None and halt.first_audio_ms is not None
        assert halt.first_sentence_ms <= halt.first_audio_ms
        assert [name for name, _ in halt.tools] == ["control_halt"]
    synthesizer = tested.synthesizer
    assert isinstance(synthesizer, ToneSynthesizer)
    said = synthesizer.spoken[len(requests) :]  # after the requests themselves
    assert said.count(t("halt.done", "fr")) == 2
    assert t("halt.not_saved", "fr") not in said  # the pause was written, each time
    assert question.answer == "Bruxelles. C'est la capitale."  # not paused, not halted


async def test_the_requests_are_synthesized_at_the_capture_rate_before_measuring() -> None:
    sleeps = Sleeps()
    tested = suite([r.input for r in REQUESTS], sleeps)
    await latency.run_suite(tested, REQUESTS, requests_text="x")
    synthesizer = tested.synthesizer
    assert isinstance(synthesizer, ToneSynthesizer)
    assert synthesizer.spoken[: len(REQUESTS)] == [r.input for r in REQUESTS]
    transcriber = tested.transcriber
    assert isinstance(transcriber, ScriptedTranscriber)
    # 50 ms per word: "Bonjour Jarvis." lasts 0.1 s once resampled to 16 kHz.
    assert transcriber.durations[0] == pytest.approx(0.1, abs=0.005)
    assert CAPTURE_SAMPLE_RATE == 16_000


async def test_a_request_not_heard_is_kept_without_timings() -> None:
    sleeps = Sleeps()
    requests = [Request(kind="question", input="Quelle heure est-il ?")]
    run = await latency.run_suite(suite([""], sleeps), requests, requests_text="x")
    (measure,) = run.measures
    assert measure.heard == "" and measure.transcript_ms is None
    assert run.stats()["question"]["first_audio"]["n"] == 0


class DownLLM:
    """A model server that is not running."""

    async def stream_chat(self, *args: object, **kwargs: object) -> AsyncIterator[LLMDelta]:
        raise EngineUnavailableError("the LLM server is unreachable")
        yield LLMDelta()  # pragma: no cover - an async generator


async def test_requests_the_model_never_answered_are_reported() -> None:
    """On 2026-12-11 the model server was down for a whole run: the questions got no
    answer and the report said nothing (M2-05)."""
    sleeps = Sleeps()
    texts = [r.input for r in REQUESTS]
    down = suite(texts, sleeps, llm=DownLLM())
    run = await latency.run_suite(down, REQUESTS, requests_text="x")
    (warning,) = run.warnings
    assert "1 of 1 requests got no answer from the model" in warning
    assert f"WARNING: {warning}" in latency.report(run)


def test_unheard_requests_and_fast_ones_need_no_model_answer() -> None:
    measures = [
        Measure("question", "q", "", ""),  # not heard: no transcript, no warning here
        Measure("fast", "Stop.", "Stop.", "", transcript_ms=100.0),  # nothing to say
        Measure("tool", "t", "t", "Il fait beau.", transcript_ms=100.0, first_token_ms=300.0),
    ]
    assert latency.answer_warnings(measures) == []
    silent = [
        Measure("question", "q", "q", "", transcript_ms=100.0),
        Measure("tool", "t", "t", "", transcript_ms=100.0),
    ]
    (warning,) = latency.answer_warnings([*measures, *silent])
    assert warning.startswith("2 of 3 requests got no answer")


def test_a_kind_with_unanswered_requests_gets_no_verdict() -> None:
    answered = Measure(
        "question", "q1", "q1", "Oui.", transcript_ms=100.0, first_token_ms=300.0,
        first_sentence_ms=400.0, first_audio_ms=1200.0,
    )  # fmt: skip
    silent = Measure("question", "q2", "q2", "", transcript_ms=100.0)
    run = LatencyRun(
        model="m", stt_model="s", voice="v", started_at="2026-12-11T06:00:00+00:00",
        requests="x", duration_s=1.0, measures=[answered, silent],
        warnings=latency.answer_warnings([answered, silent]),
    )  # fmt: skip
    report = latency.report(run)
    assert "question: first audio" not in report and "WARNING: 1 of 2" in report


async def test_the_gpu_is_watched_during_the_whole_run() -> None:
    sleeps = Sleeps()
    tested = suite([r.input for r in REQUESTS[:2]], sleeps)
    transcriber = tested.transcriber
    assert isinstance(transcriber, ScriptedTranscriber)

    def sample() -> GpuState | None:
        # Full power while warming up, then the laptop lowers the limit (seen on 2026-12-08).
        if len(transcriber.texts) == 2:
            return GpuState("P0", 104.5, 2400, 95.0)
        return GpuState("P5", 20.0, 800, 33.0)

    run = await latency.run_suite(
        tested, REQUESTS[:2], requests_text="x", sample_gpu=sample, scheme="Turbo"
    )
    assert run.gpu == {"pstate": "P0", "power_w": 104.5, "clock_mhz": 2400, "power_limit_w": 95.0}
    assert run.gpu_limit_w == 33.0 and run.power_scheme == "Turbo"
    (warning,) = run.warnings
    assert "33 W" in warning


@pytest.mark.parametrize(
    ("scheme", "gpu", "limit", "warned"),
    [
        ("Performance", GpuState("P0", 110.0, 2400), 95.0, []),
        ("Silent", GpuState("P0", 110.0, 2400), 95.0, ["Silent"]),
        ("Turbo", GpuState("P5", 32.0, 800), 95.0, ["32 W"]),
        ("Turbo", GpuState("P0", 110.0, 2400), 33.0, ["33 W"]),
        (None, None, None, []),
    ],
)
def test_the_machine_state_warns_when_timings_would_be_skewed(
    scheme: str | None, gpu: GpuState | None, limit: float | None, warned: list[str]
) -> None:
    warnings = latency.machine_warnings(scheme, gpu, limit)
    assert len(warnings) == len(warned)
    assert all(word in warning for word, warning in zip(warned, warnings, strict=True))


def test_the_90th_percentile_is_the_nearest_rank() -> None:
    assert latency.percentile([5.0], 0.9) == 5.0
    assert latency.percentile([float(v) for v in range(1, 11)], 0.9) == 9.0
    assert latency.percentile([float(v) for v in range(1, 21)], 0.9) == 18.0
    assert latency.percentile([float(v) for v in range(1, 21)], 0.5) == 10.0


def run_of(measures: list[Measure]) -> LatencyRun:
    return LatencyRun(
        model="gemma4:26b",
        stt_model="large-v3-turbo",
        voice="ff_siwis",
        started_at="2026-12-08T09:30:00+00:00",
        requests="abc123",
        duration_s=200.0,
        measures=measures,
        power_scheme="Turbo",
        gpu={"pstate": "P0", "power_w": 104.5, "clock_mhz": 2400, "power_limit_w": 95.0},
        gpu_limit_w=95.0,
    )


def measure(kind: str, first_audio: float | None, transcript: float = 200.0) -> Measure:
    return Measure(
        kind=kind,
        input=f"{kind} {first_audio}",
        heard="x",
        answer="y",
        transcript_ms=transcript,
        first_token_ms=None if first_audio is None else first_audio - 300,
        first_sentence_ms=None if first_audio is None else first_audio - 100,
        first_audio_ms=first_audio,
    )


def test_stats_give_median_and_90th_percentile_per_kind_and_stage() -> None:
    run = run_of([measure("question", float(ms)) for ms in range(1000, 2000, 100)])
    first_audio = run.stats()["question"]["first_audio"]
    assert first_audio == {"median": 1450.0, "p90": 1800.0, "n": 10}
    assert run.stats()["tool"]["transcript"] == {"median": None, "p90": None, "n": 0}


def test_the_report_compares_first_audio_with_the_targets() -> None:
    run = run_of([measure("question", 1500.0), measure("fast", 1200.0), measure("tool", 2500.0)])
    text = latency.report(run)
    assert "gemma4:26b" in text and "Turbo" in text and "104 W" in text
    assert "lowest power limit 95 W" in text
    assert "question" in text and "1500" in text
    assert "target 1800 ms: met" in text
    assert "target 1000 ms: not met" in text


def test_the_report_lists_the_tools_slower_than_a_second() -> None:
    # M2-08: over 1 s, Jarvis should say a holding phrase (technical spec, section 5).
    slow, quick = measure("tool", 2500.0), measure("tool", 900.0)
    slow.tools = [("web_search", 1400.0)]
    quick.tools = [("web_search", 600.0), ("weather_forecast", 120.0)]
    run = run_of([slow, quick])
    assert latency.slow_tools(run) == {"web_search": (1, 2, 1400.0)}
    text = latency.report(run)
    assert "web_search" in text and "1000 / 1400 (2)" in text
    assert "over 1 s, for the holding phrase: web_search (1 of 2)" in text
    assert "over 1 s, for the holding phrase: none" in latency.report(run_of([quick]))


def test_the_report_compares_the_timers_and_time_with_the_memory_requests() -> None:
    memory = [
        Measure("fast", "Oublie x", "", "", first_sentence_ms=ms, group="memory")
        for ms in (400, 420)
    ]
    grammar = [
        Measure("fast", "Quelle heure", "", "", first_sentence_ms=ms, group="grammar")
        for ms in (430, 450, 470)
    ]
    stop = Measure("fast", "Stop.", "", "", group="stop")  # nothing rings: nothing said
    run = run_of([*memory, *grammar, stop])
    assert latency.grammar_versus_memory(run) == (450.0, 410.0)
    assert "memory 410 ms (+40 ms; M2-04 allows 50): met" in latency.report(run)
    assert latency.grammar_versus_memory(run_of(grammar)) is None


@pytest.mark.parametrize(
    ("text", "memory", "group"),
    [
        ("Jarvis, stop.", [], "stop"),
        ("Jarvis, arrête tout.", [], "halt"),
        ("Oublie x.", ["x"], "memory"),
        ("Quelle heure est-il ?", [], "grammar"),
    ],
)
def test_each_fast_request_has_its_group(text: str, memory: list[str], group: str) -> None:
    request = latency.Request(kind="fast", input=text, memory=memory)
    assert latency.fast_group(request, "Jarvis") == group


def test_save_writes_the_results_and_one_summary_line(tmp_path: Path) -> None:
    run = run_of([measure("question", 1500.0), measure("tool", 2500.0)])
    path = latency.save(run, tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "latency-20261208T0930-gemma4_26b.json"
    assert saved["stats"]["question"]["first_audio"]["median"] == 1500.0
    assert len(saved["measures"]) == 2
    latency.save(run, tmp_path)
    summary = (tmp_path / "latency.md").read_bytes().decode("utf-8")
    assert "\r" not in summary and summary.count("| 2026-12-08T09:30 | gemma4:26b |") == 2
    assert "| 1500 / 1500 |" in summary  # question first audio: median / p90
    assert "| 104 W P0, limit 95 W |" in summary


async def test_a_request_that_fails_leaves_no_household_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review of M3-07 PR 3b: the request's household is closed and removed whatever fails
    # (on Windows, a file still open could not be removed).
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    tested = suite(["Arrête tout."], Sleeps())

    def broken(*args: Any, **kwargs: Any) -> ToolRegistry:
        raise RuntimeError("a plugin would not load")

    monkeypatch.setattr(tested.plugins, "registry", broken)
    request = Request(kind="fast", input="On arrête tout.")
    with pytest.raises(RuntimeError, match="would not load"):
        await tested.replay(request, await tested.speak(request))
    assert list(tmp_path.iterdir()) == []


# --- M3-10: identification on, speakers taking turns, one session ------------------------

PITCHES = {"v1": 200, "v2": 325, "v3": 475}


def tone(voice: str, text: str) -> npt.NDArray[np.float32]:
    """A speaker's "voice": 2 s of a tone at its pitch, which the fake encoder hears."""
    time = np.arange(2 * CAPTURE_SAMPLE_RATE) / CAPTURE_SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * PITCHES[voice] * time)).astype(np.float32)


def with_speakers(
    texts: Sequence[str],
    voices: Sequence[str] = ("v1", "v2"),
    render: latency.Render = tone,
) -> Suite:
    tested = suite(texts, Sleeps())
    tested.speakers = latency.Speakers(
        voices, render, FakeSpeakerEncoder(), FakeVoiceActivityDetector()
    )
    return tested


QUESTIONS = [
    Request(kind="warm_up", input="Bonjour Jarvis."),
    Request(kind="question", input="Quelle est la capitale de la Belgique ?"),
    Request(kind="question", input="Quelle est la capitale de la France ?"),
    Request(kind="question", input="Quelle est la capitale de l'Italie ?"),
]


async def test_with_speakers_the_requests_take_turns_in_one_session_each_identified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    talks: list[Any] = []
    real = latency.Talk

    def counted(*args: Any, **kwargs: Any) -> Any:
        talks.append(kwargs.get("identify"))
        return real(*args, **kwargs)

    monkeypatch.setattr(latency, "Talk", counted)
    tested = with_speakers([r.input for r in QUESTIONS])
    run = await latency.run_suite(tested, QUESTIONS, requests_text="x")
    assert len(talks) == 1 and talks[0] is not None  # one session, identification on
    # The warm-up is the first voice's; then they take turns.
    assert [m.speaker for m in run.measures] == [1, 0, 1]
    assert all(m.identified and m.identity == "recognised" for m in run.measures)
    assert all(m.first_audio_ms is not None for m in run.measures)
    # When identification was ready, from the end of speech: before the model's answer.
    assert all(
        m.identify_ms is not None
        and m.first_token_ms is not None
        and m.identify_ms <= m.first_token_ms
        for m in run.measures
    )
    assert run.speakers == 2
    report = latency.report(run)
    assert (
        "2 enrolled voices taking turns in one session; identified: 3 of 3 "
        "(0 too short, 0 without identification; 0 stops, which need nobody, left out)" in report
    )
    assert "identity ready: median" in report


async def test_a_turn_heard_as_another_member_is_counted_wrong() -> None:
    def borrowed(voice: str, text: str) -> npt.NDArray[np.float32]:
        # The second voice enrols as itself, but says the requests in the first one's.
        return tone("v1" if voice == "v2" and "capitale" in text else voice, text)

    tested = with_speakers([r.input for r in QUESTIONS], render=borrowed)
    run = await latency.run_suite(tested, QUESTIONS, requests_text="x")
    assert [m.identified for m in run.measures] == [False, True, False]
    assert "identified: 1 of 3" in latency.report(run)


async def test_stop_everything_in_one_session_pauses_only_its_own_request() -> None:
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="fast", input="Arrête tout."),
        Request(kind="question", input="Quelle est la capitale de la Belgique ?"),
    ]
    tested = with_speakers([r.input for r in requests])
    run = await latency.run_suite(tested, requests, requests_text="x")
    halt, question = run.measures
    assert [name for name, _ in halt.tools] == ["control_halt"]
    assert question.answer == "Bruxelles. C'est la capitale."  # not paused


def test_a_run_with_speakers_says_so_in_its_summary_line(tmp_path: Path) -> None:
    run = run_of([measure("question", 1500.0)])
    run.speakers = 3
    latency.save(run, tmp_path)
    summary = (tmp_path / "latency.md").read_text(encoding="utf-8")
    assert summary.splitlines()[-1].endswith(f"| {run.requests}, 3 speakers |")


async def test_in_one_session_each_request_still_finds_its_own_world(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="fast", input="Arrête tout."),
        Request(kind="fast", input="Ajoute du lait à la liste de courses."),
        Request(kind="fast", input="Lis-moi la liste de courses.", lists={"courses": ["pain"]}),
    ]
    resumed: list[bool] = []
    real = latency.Household.resume

    def resume(self: Any, **kwargs: Any) -> Any:
        resumed.append(kwargs["logged"])
        return real(self, **kwargs)

    monkeypatch.setattr(latency.Household, "resume", resume)
    tested = with_speakers([r.input for r in requests])
    run = await latency.run_suite(tested, requests, requests_text="x")
    read = run.measures[-1]
    assert "pain" in read.answer and "lait" not in read.answer  # the lists set afresh
    assert resumed == [False]  # the pause lifted once, after "stop everything", unlogged


async def test_in_one_session_a_turn_without_an_answer_has_none_not_another_s() -> None:
    # A shared conversation's last answer is another thread's after a turn that says
    # nothing ("Stop." with nothing ringing): the measure keeps the turn's own.
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="question", input="Quelle est la capitale de la Belgique ?"),
        Request(kind="fast", input="Stop."),
        Request(kind="question", input="Quelle est la capitale de la France ?"),
    ]
    tested = with_speakers([r.input for r in requests], voices=("v1", "v2", "v3"))
    run = await latency.run_suite(tested, requests, requests_text="x")
    question, stop, _ = run.measures
    assert question.answer == "Bruxelles. C'est la capitale." and stop.answer == ""


async def test_a_turn_too_short_to_identify_is_reported_apart() -> None:
    def short(voice: str, text: str) -> npt.NDArray[np.float32]:
        sound = tone(voice, text)
        return sound[: len(sound) // 4] if "Belgique" in text else sound  # 0.5 s

    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="question", input="Quelle est la capitale de la Belgique ?"),
        Request(kind="fast", input="Stop."),  # needs nobody: not judged
        Request(kind="question", input="Quelle est la capitale de la France ?"),
    ]
    tested = with_speakers([r.input for r in requests], render=short)
    run = await latency.run_suite(tested, requests, requests_text="x")
    brief, stop, question = run.measures
    assert brief.identified is False and brief.identity == "too_short"
    assert brief.identify_ms is not None
    assert stop.identified is None and stop.identity is None and stop.identify_ms is None
    assert question.identified is True
    report = latency.report(run)
    assert (
        "identified: 1 of 2 (1 too short, 0 without identification; 1 stops, which need "
        "nobody, left out)" in report
    )
    # The identity's readiness: only the voices the encoder looked at.
    assert f"median {question.identify_ms:.0f} ms, p90" in report


async def test_a_stop_is_never_judged_even_when_a_short_verdict_comes_first() -> None:
    # Review of M3-10 PR 4: Talk cancels a stop's identification, which a too-short
    # verdict (the detector alone) may beat: a stop is left out whatever won.
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="fast", input="Arrête tout."),
        Request(kind="fast", input="Stop."),
    ]

    def brief(voice: str, text: str) -> npt.NDArray[np.float32]:
        sound = tone(voice, text)
        return sound[: len(sound) // 4] if text in ("Arrête tout.", "Stop.") else sound

    tested = with_speakers([r.input for r in requests], render=brief)
    run = await latency.run_suite(tested, requests, requests_text="x")
    assert [(m.identified, m.identity) for m in run.measures] == [(None, None), (None, None)]
    assert "identified: 0 of 0 (0 too short, 0 without identification; 2 stops" in (
        latency.report(run)
    )


async def test_in_one_session_each_request_remembers_only_its_own_facts() -> None:
    # Review of M3-10 PR 4: a fact a request leaves (a forget that missed) is not in the
    # next one's recall.
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="question", input="Quel âge a Moustache ?", memory=["Moustache a 4 ans."]),
        Request(kind="question", input="Où habite Camille ?", memory=["Camille habite Namur."]),
    ]
    tested = with_speakers([r.input for r in requests])
    remembered: list[list[str]] = []

    def kept(measure: latency.Measure) -> None:
        assert tested._session is not None
        remembered.append([fact.text for fact in tested._session.memory.all()])

    await latency.run_suite(tested, requests, requests_text="x", progress=kept)
    assert remembered == [["Moustache a 4 ans."], ["Camille habite Namur."]]


async def test_a_call_policy_denies_is_reported() -> None:
    # A voice nobody enrolled runs as a guest: its list change is refused, and that
    # refusal is timed as an answer, so the report says so.
    requests = [
        Request(kind="warm_up", input="Bonjour Jarvis."),
        Request(kind="fast", input="Ajoute du lait à la liste de courses."),
    ]

    def stranger(voice: str, text: str) -> npt.NDArray[np.float32]:
        return tone("v3" if "lait" in text else voice, text)

    tested = with_speakers([r.input for r in requests], render=stranger)
    run = await latency.run_suite(tested, requests, requests_text="x")
    (added,) = run.measures
    assert added.denied == ["list_add"] and added.identified is False
    assert "denied by policy: 1 calls (list_add), timed as answers" in latency.report(run)


async def test_a_voice_enrolment_keeps_refusing_gives_up_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review of M3-10 PR 4: a synthetic voice says the same each round, so a refused one
    # would be refused forever.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def mute(voice: str, text: str) -> npt.NDArray[np.float32]:
        return tone(voice, text) if voice == "v1" else np.zeros(100, np.float32)

    tested = with_speakers([r.input for r in QUESTIONS], render=mute)
    closed: list[bool] = []
    real = tested.plugins.aclose

    async def aclose() -> None:
        closed.append(True)
        await real()

    monkeypatch.setattr(tested.plugins, "aclose", aclose)
    with pytest.raises(latency.VoiceNotEnrolledError, match="v2"):
        await latency.run_suite(tested, QUESTIONS, requests_text="x")
    assert closed == [True] and list(tmp_path.iterdir()) == []


async def test_a_session_that_fails_leaves_no_household_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    tested = with_speakers([r.input for r in QUESTIONS])

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the lists would not fill")

    monkeypatch.setattr(tested.plugins, "fill_lists", broken)
    closed: list[bool] = []
    real = tested.plugins.aclose

    async def aclose() -> None:
        closed.append(True)
        await real()

    monkeypatch.setattr(tested.plugins, "aclose", aclose)
    with pytest.raises(RuntimeError, match="would not fill"):
        await latency.run_suite(tested, QUESTIONS, requests_text="x")
    assert closed == [True] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failing", ["open", "fill_lists"])
async def test_the_plugins_close_even_when_the_session_does_not(
    failing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Opening the plugins fails (the session half open) or a request fails, and then
    # the voice loop's own closing fails too: the plugin processes still stop.
    tested = with_speakers([r.input for r in QUESTIONS])

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"{failing} failed")

    async def unclosable(self: Any) -> None:
        raise RuntimeError("the voice loop would not close")

    monkeypatch.setattr(tested.plugins, failing, broken)
    monkeypatch.setattr(latency.Talk, "close", unclosable)
    closed: list[bool] = []
    real = tested.plugins.aclose

    async def aclose() -> None:
        closed.append(True)
        await real()

    monkeypatch.setattr(tested.plugins, "aclose", aclose)
    # Opening failed: that is what is reported, not the closing after it.
    expected = f"{failing} failed" if failing == "open" else "would not close"
    with pytest.raises(RuntimeError, match=expected):
        await latency.run_suite(tested, QUESTIONS, requests_text="x")
    assert closed == [True]


def test_a_turn_whose_identification_was_cut_is_counted_apart() -> None:
    # Nothing heard, a made-up phrase, unsure: the reply ends first and cancels the
    # identification. Not taken for a wrong voice.
    cut, right = measure("question", 1500.0), measure("question", 1600.0)
    cut.identified, cut.identity = False, None
    right.identified, right.identity, right.identify_ms = True, "recognised", 20.0
    run = run_of([cut, right])
    run.speakers = 2
    assert "identified: 1 of 2 (0 too short, 1 without identification; 0 stops" in (
        latency.report(run)
    )


async def test_a_denied_halt_is_counted_as_denied() -> None:
    def outcome(denied: bool) -> ToolOutcome:
        return ToolOutcome(status=ToolStatus.FAILED, summary="denied", denied=denied)

    async def run(request: ToolCallRequest, **context: Any) -> tuple[Any, ToolOutcome]:
        return None, outcome(True)

    halts = [outcome(True), outcome(False), None]  # denied, allowed, not built in

    async def stop_everything(**context: Any) -> ToolOutcome | None:
        return halts.pop(0)

    registry = SimpleNamespace(run=run, stop_everything=stop_everything)
    denied: list[str] = []
    calls = latency._time_calls(registry, denied)  # type: ignore[arg-type]
    for _ in range(3):
        await registry.stop_everything()
    await registry.run(ToolCallRequest(id="c1", name="list_add", arguments={}))
    assert denied == ["control_halt", "list_add"] and len(calls) == 4


async def test_a_cancelled_close_after_a_failed_opening_still_stops_the_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tested = with_speakers([r.input for r in QUESTIONS])

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("open failed")

    async def cancelled(self: Any) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(tested.plugins, "open", broken)
    monkeypatch.setattr(latency.Talk, "close", cancelled)
    closed: list[bool] = []
    real = tested.plugins.aclose

    async def aclose() -> None:
        closed.append(True)
        await real()

    monkeypatch.setattr(tested.plugins, "aclose", aclose)
    with pytest.raises(asyncio.CancelledError):
        await latency.run_suite(tested, QUESTIONS, requests_text="x")
    assert closed == [True]
