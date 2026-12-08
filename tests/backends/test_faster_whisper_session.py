"""Incremental faster-whisper session (ticket P-02b, ADR 0009), against a word-coded stand-in.

Each "word" is 0.25 s of one constant amplitude, so the stand-in model can read back
exactly which words an audio slice contains. A cut inside a word would show up as a
repeated or lost word, which is what these tests look for.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from jarvis.backends.faster_whisper import FasterWhisperSession, FasterWhisperTranscriber
from jarvis.shared.buffered_session import BufferedSession
from jarvis.shared.config import STTSettings
from jarvis.shared.engines import AudioChunk, EngineUnavailableError, TranscriptionSession

RATE = 16_000
WORD_S, GAP_S, PAUSE_S = 0.25, 0.05, 0.5  # a 50 ms gap is not a pause; 500 ms is
VOCABULARY = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"]
PAUSE = "|"


def amplitude(word: str) -> float:
    return (VOCABULARY.index(word) + 1) / 20


def utterance(*tokens: str) -> np.ndarray:
    """Words separated by short gaps; `PAUSE` inserts a real pause."""
    parts: list[np.ndarray] = []
    for token in tokens:
        if token == PAUSE:
            parts.append(np.zeros(int(PAUSE_S * RATE), np.float32))
        else:
            parts.append(np.full(int(WORD_S * RATE), amplitude(token), np.float32))
            parts.append(np.zeros(int(GAP_S * RATE), np.float32))
    return np.concatenate(parts)


def runs(audio: np.ndarray) -> list[tuple[int, int, float]]:
    """(start, end, value) of each constant non-zero run."""
    out: list[tuple[int, int, float]] = []
    start = None
    for i, value in enumerate(np.append(audio, 0.0)):
        if start is not None and value != audio[start]:
            out.append((start, i, float(audio[start])))
            start = None
        if start is None and value != 0.0 and i < len(audio):
            start = i
    return out


def read_words(audio: np.ndarray) -> list[str]:
    return [VOCABULARY[round(v * 20) - 1] for _, _, v in runs(audio)]


def find_speech(audio: np.ndarray) -> list[tuple[int, int]]:
    """Stand-in for Silero VAD: speech regions, split at silences of 300 ms or more."""
    regions: list[tuple[int, int]] = []
    for start, end, _ in runs(audio):
        if regions and start - regions[-1][1] < 0.3 * RATE:
            regions[-1] = (regions[-1][0], end)
        else:
            regions.append((start, end))
    return regions


class WordModel:
    """Shaped like `faster_whisper.WhisperModel`; reads the word-coded audio back."""

    supported_languages = ("en", "fr", "nl")

    def __init__(self, language_probs: Sequence[tuple[str, float]] = (("fr", 1.0),)) -> None:
        self.language_probs = list(language_probs)
        self.calls: list[dict[str, Any]] = []
        self.detections = 0
        self.gate: threading.Event | None = None  # when set, passes wait for it
        self.running = 0
        self.overlap = 0
        self.fail_with: Exception | None = None

    def transcribe(self, audio: np.ndarray, **options: Any) -> tuple[Any, Any]:
        self.running += 1
        self.overlap = max(self.overlap, self.running)
        try:
            if self.gate is not None:
                assert self.gate.wait(5)
            self.calls.append({**options, "samples": len(audio)})
            if self.fail_with is not None:
                raise self.fail_with
            words = read_words(audio)
        finally:
            self.running -= 1
        text = " " + " ".join(words) + "." if words else ""
        segments = (
            [SimpleNamespace(text=text, avg_logprob=-0.1, tokens=list(words))] if words else []
        )
        return iter(segments), SimpleNamespace(language=options["language"])

    def detect_language(self, audio: np.ndarray, **options: Any) -> tuple[str, float, list[Any]]:
        self.detections += 1
        best = max(self.language_probs, key=lambda p: p[1])
        return best[0], best[1], self.language_probs


def make(
    model: WordModel | None = None, prompts: dict[str, str] | None = None, **settings: Any
) -> tuple[FasterWhisperTranscriber, WordModel]:
    model = model or WordModel()

    def loader(name: str, *, device: str, compute_type: str, download_root: str | None) -> Any:
        return model

    transcriber = FasterWhisperTranscriber.load(
        STTSettings(**settings),
        hardware="nvidia-cuda",
        load_model=loader,
        find_speech=find_speech,
        prompts=prompts,
    )
    model.calls.clear()  # forget the warm-up
    return transcriber, model


async def speak(session: TranscriptionSession, audio: np.ndarray, block: int = 320) -> None:
    """Feed like the microphone does, letting background passes finish as they would."""
    assert isinstance(session, FasterWhisperSession)
    for start in range(0, len(audio), block):
        session.feed(AudioChunk(audio[start : start + block], RATE))
        await session.drain()


def words(text: str) -> list[str]:
    return text.replace(".", "").split()


# --- Incremental behaviour -------------------------------------------------------------------


async def test_text_is_committed_at_pauses_while_the_person_speaks() -> None:
    transcriber, model = make()
    session = transcriber.open_session(["fr"])
    audio = utterance("un", "deux", PAUSE, "trois", "quatre", PAUSE, "cinq", "six")

    await speak(session, audio)
    assert session.partial().startswith("un deux. trois quatre.")  # before the release
    passes_before_finish = len(model.calls)
    transcript = await session.finish()

    assert words(transcript.text) == ["un", "deux", "trois", "quatre", "cinq", "six"]
    assert transcript.lang == "fr"
    assert transcript.duration_s == pytest.approx(len(audio) / RATE)
    final = model.calls[passes_before_finish:]
    assert len(final) == 1
    assert final[0]["samples"] < len(audio) / 2  # only the tail is left at the end


@pytest.mark.parametrize("seed", range(8))
async def test_no_word_is_lost_or_repeated(seed: int) -> None:
    rng = np.random.default_rng(seed)
    tokens: list[str] = []
    for _ in range(rng.integers(6, 16)):
        tokens.append(str(rng.choice(VOCABULARY)))
        if rng.random() < 0.3:
            tokens.append(PAUSE)
    transcriber, _ = make(pass_interval_s=float(rng.choice([0.3, 0.5, 1.0])))
    session = transcriber.open_session(["fr"])

    await speak(session, utterance(*tokens), block=int(rng.integers(100, 1000)))
    transcript = await session.finish()

    assert words(transcript.text) == [t for t in tokens if t != PAUSE]


async def test_continuous_speech_is_transcribed_whole_at_finish() -> None:
    transcriber, model = make()
    session = transcriber.open_session(["fr"])
    audio = utterance("un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit")

    await speak(session, audio)
    transcript = await session.finish()

    assert words(transcript.text) == [
        "un",
        "deux",
        "trois",
        "quatre",
        "cinq",
        "six",
        "sept",
        "huit",
    ]
    assert model.calls[-1]["samples"] == len(audio)  # nothing could be committed


async def test_committed_text_is_the_context_of_later_passes() -> None:
    transcriber, model = make()
    session = transcriber.open_session(["fr"])

    await speak(session, utterance("un", "deux", PAUSE, "trois"))
    await session.finish()

    assert model.calls[0].get("initial_prompt") is None
    assert model.calls[-1]["initial_prompt"] == "un deux."


async def test_every_pass_starts_with_the_language_prompt() -> None:
    # Background passes and the final pass alike, before the committed text (M1-05).
    transcriber, model = make(prompts={"fr": "Bonjour Jarvis."})
    session = transcriber.open_session(["fr"])

    await speak(session, utterance("un", "deux", PAUSE, "trois"))
    await session.finish()

    assert len(model.calls) > 1
    assert model.calls[0]["initial_prompt"] == "Bonjour Jarvis."
    assert model.calls[-1]["initial_prompt"] == "Bonjour Jarvis. un deux."


async def test_a_detected_language_gets_its_own_sentence() -> None:
    model = WordModel(language_probs=[("nl", 0.8), ("fr", 0.2)])
    transcriber, model = make(model, prompts={"fr": "Bonjour Jarvis.", "nl": "Hallo Jarvis."})
    session = transcriber.open_session(["fr", "nl"])

    await speak(session, utterance("un", "deux", PAUSE, "trois"))
    await session.finish()

    assert model.detections >= 1
    assert {call["initial_prompt"].split(" un")[0] for call in model.calls} == {"Hallo Jarvis."}


async def test_passes_are_paced_and_never_overlap() -> None:
    transcriber, model = make(pass_interval_s=1.0)
    session = transcriber.open_session(["fr"])
    audio = utterance(*(["un", "deux", PAUSE] * 5))  # about 4.5 s

    for start in range(0, len(audio), 320):  # no waiting: passes pile up if not paced
        session.feed(AudioChunk(audio[start : start + 320], RATE))
        await asyncio.sleep(0)
    await session.finish()

    assert model.overlap == 1
    assert len(model.calls) <= len(audio) / RATE / 1.0 + 1


async def test_finish_waits_for_the_pass_in_flight() -> None:
    transcriber, model = make(pass_interval_s=0.5)
    model.gate = threading.Event()
    session = transcriber.open_session(["fr"])
    for start in range(0, int(0.6 * RATE), 320):
        session.feed(AudioChunk(utterance("un", "deux")[start : start + 320], RATE))
    finishing = asyncio.ensure_future(session.finish())
    await asyncio.sleep(0.05)
    assert not finishing.done()

    model.gate.set()
    transcript = await finishing
    assert words(transcript.text) == ["un", "deux"]
    assert model.overlap == 1


async def test_cancel_stops_passes_and_drops_the_audio() -> None:
    transcriber, model = make(pass_interval_s=0.5)
    session = transcriber.open_session(["fr"])
    assert isinstance(session, FasterWhisperSession)
    await speak(session, utterance("un", "deux", PAUSE, "trois"))
    calls = len(model.calls)

    await session.cancel()

    assert session.buffered_s == 0.0
    with pytest.raises(RuntimeError, match="closed"):
        session.feed(AudioChunk(utterance("un"), RATE))
    with pytest.raises(RuntimeError, match="closed"):
        await session.finish()
    await asyncio.sleep(0.05)
    assert len(model.calls) == calls


async def test_silence_gives_empty_text_without_running_the_model() -> None:
    transcriber, model = make()
    session = transcriber.open_session(["fr", "nl"])

    await speak(session, np.zeros(3 * RATE, np.float32))
    transcript = await session.finish()

    assert (transcript.text, transcript.confidence, transcript.lang) == ("", 0.0, "fr")
    assert model.calls == [] and model.detections == 0


async def test_language_is_detected_once_among_the_enabled_ones() -> None:
    model = WordModel(language_probs=[("en", 0.6), ("nl", 0.3), ("fr", 0.1)])
    transcriber, _ = make(model)
    session = transcriber.open_session(["fr", "nl"])

    await speak(session, utterance("un", "deux", "trois", "quatre", PAUSE, "cinq", PAUSE, "six"))
    transcript = await session.finish()

    assert transcript.lang == "nl"
    assert model.detections == 1
    assert {call["language"] for call in model.calls} == {"nl"}


async def test_a_background_failure_surfaces_at_finish() -> None:
    transcriber, model = make(pass_interval_s=0.5)
    session = transcriber.open_session(["fr"])
    model.fail_with = RuntimeError("CUDA failed with error out of memory")

    await speak(session, utterance("un", "deux", "trois"))
    with pytest.raises(EngineUnavailableError, match="out of memory"):
        await session.finish()


async def test_feed_rejects_another_sample_rate() -> None:
    transcriber, _ = make()
    with pytest.raises(ValueError, match="16000 Hz"):
        transcriber.open_session(["fr"]).feed(AudioChunk(np.zeros(480, np.float32), 48_000))


def test_incremental_can_be_turned_off() -> None:
    transcriber, _ = make(incremental=False)
    assert isinstance(transcriber.open_session(["fr"]), BufferedSession)
    assert isinstance(make()[0].open_session(["fr"]), FasterWhisperSession)


def test_open_session_checks_languages() -> None:
    transcriber, _ = make()
    with pytest.raises(ValueError, match="language"):
        transcriber.open_session([])
    with pytest.raises(ValueError, match="'xx'"):
        transcriber.open_session(["fr", "xx"])


async def test_final_latency_is_logged_but_never_the_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    transcriber, _ = make()
    caplog.set_level(logging.DEBUG)
    session = transcriber.open_session(["fr"])

    await speak(session, utterance("quatre", "trois", "deux", "un", PAUSE, "neuf"))
    await session.finish()

    (record,) = [r for r in caplog.records if "incrementally" in r.getMessage()]
    assert record.levelno == logging.INFO
    assert record.final_ms >= 0 and record.passes >= 1 and record.commits >= 1  # type: ignore[attr-defined]
    assert record.device == "cuda" and record.lang == "fr"  # type: ignore[attr-defined]
    for r in caplog.records:
        text = r.getMessage() + str(vars(r))
        assert "quatre" not in text and "neuf" not in text


async def test_a_cancelled_finish_still_drops_the_audio() -> None:
    # Barge-in or Ctrl+C can cancel the task waiting in finish().
    transcriber, model = make(pass_interval_s=0.5)
    model.gate = threading.Event()
    session = transcriber.open_session(["fr"])
    assert isinstance(session, FasterWhisperSession)
    for start in range(0, int(1.2 * RATE), 320):
        session.feed(AudioChunk(utterance("un", PAUSE, "deux")[start : start + 320], RATE))
    finishing = asyncio.ensure_future(session.finish())
    await asyncio.sleep(0.05)

    finishing.cancel()
    await asyncio.gather(finishing, return_exceptions=True)
    model.gate.set()

    assert session.buffered_s == 0.0 and session.partial() == ""
    await asyncio.sleep(0.05)
    assert session.buffered_s == 0.0 and session.partial() == ""  # the late pass is ignored


async def test_cancel_also_forgets_committed_text() -> None:
    transcriber, _ = make()
    session = transcriber.open_session(["fr"])
    await speak(session, utterance("un", "deux", PAUSE, "trois"))
    assert session.partial()

    await session.cancel()
    assert session.partial() == ""


async def test_a_voice_filter_failure_at_finish_is_engine_unavailable() -> None:
    calls = 0

    def flaky(audio: np.ndarray) -> list[tuple[int, int]]:
        nonlocal calls
        calls += 1
        raise RuntimeError("onnxruntime: invalid input")

    transcriber = FasterWhisperTranscriber(
        WordModel(), device="cuda", settings=STTSettings(), find_speech=flaky
    )
    session = transcriber.open_session(["fr"])
    session.feed(AudioChunk(utterance("un"), RATE))

    with pytest.raises(EngineUnavailableError, match="onnxruntime"):
        await session.finish()
    assert calls == 1


async def test_without_the_voice_filter_the_final_pass_always_decodes() -> None:
    def deaf(audio: np.ndarray) -> list[tuple[int, int]]:
        return []  # the filter hears nothing; vad_filter: false must not trust it

    model = WordModel()
    transcriber = FasterWhisperTranscriber(
        model, device="cuda", settings=STTSettings(vad_filter=False), find_speech=deaf
    )
    session = transcriber.open_session(["fr"])
    session.feed(AudioChunk(utterance("sept"), RATE))

    assert words((await session.finish()).text) == ["sept"]
