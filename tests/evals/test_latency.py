"""The latency suite (ticket M1-03), with scripted engines: no GPU, no network, no waiting."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from jarvis.backends.fake import FakeLLM, FakeSpeakerEncoder, FakeVoiceActivityDetector
from jarvis.backends.power import GpuState
from jarvis.evals import latency, world
from jarvis.evals.latency import LatencyRun, Measure, Request, Suite
from jarvis.services.memory.personality import load_core
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.buffered_session import BufferedSession
from jarvis.shared.config import load_config
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioChunk,
    EngineUnavailableError,
    LLMClient,
    LLMDelta,
    Transcript,
    require_capture_rate,
)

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


def test_the_requests_file_holds_58_measured_requests_of_each_kind() -> None:
    requests = latency.load_requests()
    measured = [request for request in requests if request.kind != "warm_up"]
    kinds = {kind: sum(r.kind == kind for r in measured) for kind in latency.KINDS}
    # M2-08: alarms, reminders, lists through the model and the web search join the 50.
    assert len(measured) == 58 and kinds == {"question": 20, "fast": 22, "tool": 16}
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


# Who speaks (M3-04, PR 5b): synthetic voices of different roles take turns.


PITCHES = {"v_a": 200, "v_b": 300, "v_c": 400, "v_d": 500}


class PitchSynthesizer(ToneSynthesizer):
    """Each voice a tone of its own pitch, 0.3 s per word: the fake encoder's voices."""

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.spoken.append(text)
        rate = self.sample_rate
        hz = PITCHES.get(voice or "", 600)
        tone = (0.1 * np.sin(2 * np.pi * hz * np.arange(rate * 3 // 10) / rate)).astype(np.float32)
        for _word in text.split():
            yield AudioChunk(tone, rate)


VOICES = (("v_a", "parent"), ("v_b", "adult"), ("v_c", "teen"), ("v_d", "child"))
# Long enough to identify (1.5 s at 0.3 s a word): "Bonjour Jarvis." alone is too short.
QUESTIONS = [Request(kind="warm_up", input="Bonjour Jarvis, comment vas-tu ?")] + [
    Request(kind="question", input=f"Question numéro {n} pour toi ?") for n in range(1, 7)
]


async def speaking_suite(
    sleeps: Sleeps, llm: FakeLLM, *, speakers: bool = True, history: int | None = None
) -> Suite:
    synthesizer = PitchSynthesizer()
    found = (
        await latency.enrol_speakers(
            synthesizer,
            FakeSpeakerEncoder(),
            FakeVoiceActivityDetector(),
            CONFIG,
            ["Une phrase pour apprendre ma voix.", "Une autre phrase pour apprendre ma voix."],
            voices=VOICES,
        )
        if speakers
        else None
    )
    texts = [r.input for r in QUESTIONS]
    return Suite(
        CONFIG,
        llm,
        ScriptedTranscriber(texts),
        synthesizer,
        CORE,
        sleep=sleeps,
        in_process=True,
        speakers=found,
        history=history,
    )


def users(llm: FakeLLM) -> list[int]:
    return [sum(m.role == "user" for m in request) for request in llm.requests]


async def test_with_speakers_the_voices_take_turns_and_each_is_identified() -> None:
    llm = FakeLLM("D'accord.")
    run = await latency.run_suite(await speaking_suite(Sleeps(), llm), QUESTIONS, requests_text="x")
    # The warm-up was v_a's: the measured requests go on from v_b.
    assert [m.speaker for m in run.measures] == ["v_b", "v_c", "v_d", "v_a", "v_b", "v_c"]
    assert all(m.identified == "recognised" for m in run.measures)
    assert all(m.speaker_wait_ms is not None and m.speaker_wait_ms >= 0 for m in run.measures)
    assert run.speakers == ["v_a parent", "v_b adult", "v_c teen", "v_d child"]
    assert users(llm)[1:] == [1] * 6  # no history kept between requests: each starts afresh
    report = latency.report(run)
    assert "speaker wait" in report and "recognised 6 of 6, wrong 0" in report


async def test_with_history_each_speaker_s_conversation_goes_on() -> None:
    llm = FakeLLM("D'accord.")
    suite = await speaking_suite(Sleeps(), llm, history=8)
    run = await latency.run_suite(suite, QUESTIONS, requests_text="x")
    # v_a (warm-up), v_b, v_c, v_d, v_a, v_b, v_c: each sees their own earlier turns.
    assert users(llm) == [1, 1, 1, 1, 2, 2, 2]
    assert run.history == 8 and "history 8" in latency.report(run)


async def test_with_history_and_one_voice_the_household_s_thread_grows_and_is_cut() -> None:
    llm = FakeLLM("D'accord.")
    suite = await speaking_suite(Sleeps(), llm, speakers=False, history=4)
    await latency.run_suite(suite, QUESTIONS, requests_text="x")
    # Up to 4 kept turns, then back to 3 at once (4 * 3 // 4), as `jarvis talk` cuts.
    assert users(llm) == [1, 2, 3, 4, 5, 4, 5]
