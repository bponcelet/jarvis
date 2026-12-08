"""Engine contracts (ADR 0002) and the fakes that implement them (ticket M0-02)."""

from collections.abc import AsyncIterator

import numpy as np
import pytest

from jarvis.backends.fake import FakeLLM, FakeSpeakerEncoder, FakeSynthesizer, FakeTranscriber
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioChunk,
    ChatMessage,
    EngineUnavailableError,
    LLMClient,
    LLMDelta,
    SpeakerEncoder,
    Synthesizer,
    ToolCallRequest,
    Transcriber,
    Transcript,
    TranscriptionSession,
    UnsupportedLanguageError,
)

WEATHER_CALL = ToolCallRequest(id="call_1", name="weather", arguments={"day": "tomorrow"})


def _tone(seconds: float = 1.0, rate: int = CAPTURE_SAMPLE_RATE, hz: float = 220.0) -> AudioChunk:
    """Generated speech-like audio: never recorded, never written to disk (AGENTS rule 4)."""
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    return AudioChunk(
        samples=(0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32), sample_rate=rate
    )


def _silence(seconds: float = 1.0) -> AudioChunk:
    n = int(seconds * CAPTURE_SAMPLE_RATE)
    return AudioChunk(samples=np.zeros(n, dtype=np.float32), sample_rate=CAPTURE_SAMPLE_RATE)


async def _collect(stream: AsyncIterator[LLMDelta]) -> list[LLMDelta]:
    return [delta async for delta in stream]


# --- Protocol conformance -------------------------------------------------------------


def test_fakes_satisfy_protocols() -> None:
    assert isinstance(FakeLLM(), LLMClient)
    assert isinstance(FakeTranscriber(), Transcriber)
    assert isinstance(FakeSynthesizer(), Synthesizer)
    assert isinstance(FakeSpeakerEncoder(), SpeakerEncoder)


@pytest.mark.parametrize("protocol", [LLMClient, Transcriber, Synthesizer, SpeakerEncoder])
def test_every_interface_documents_units_and_errors(protocol: type) -> None:
    doc = " ".join(
        (getattr(protocol, name).__doc__ or "")
        for name in ("stream_chat", "transcribe", "synthesize", "embed")
        if hasattr(protocol, name)
    )
    assert "Raises" in doc
    assert "EngineUnavailableError" in doc
    if protocol is not LLMClient:
        assert "float32" in doc
        assert "kHz" in doc


# --- Value types ----------------------------------------------------------------------


def test_audio_chunk_accepts_mono_float32() -> None:
    chunk = _tone(0.5)
    assert chunk.duration_s == 0.5


@pytest.mark.parametrize(
    ("samples", "rate"),
    [
        (np.zeros(160, dtype=np.int16), CAPTURE_SAMPLE_RATE),  # wrong dtype
        (np.zeros(160, dtype=np.float64), CAPTURE_SAMPLE_RATE),  # wrong dtype
        (np.zeros((160, 2), dtype=np.float32), CAPTURE_SAMPLE_RATE),  # stereo
        (np.zeros(160, dtype=np.float32), 0),  # no sample rate
    ],
)
def test_audio_chunk_rejects_invalid_audio(samples: np.ndarray, rate: int) -> None:
    with pytest.raises(ValueError):
        AudioChunk(samples=samples, sample_rate=rate)


def test_transcript_confidence_is_a_probability() -> None:
    with pytest.raises(ValueError):
        Transcript(text="bonjour", lang="fr", confidence=1.5, duration_s=1.0)


def test_assistant_message_can_carry_tool_calls() -> None:
    message = ChatMessage("assistant", tool_calls=(WEATHER_CALL,))
    assert message.content == ""
    assert message.tool_calls[0].arguments == {"day": "tomorrow"}


def test_only_assistant_messages_carry_tool_calls() -> None:
    with pytest.raises(ValueError):
        ChatMessage("user", "salut", tool_calls=(WEATHER_CALL,))


def test_tool_message_must_reference_its_call() -> None:
    with pytest.raises(ValueError):
        ChatMessage("tool", "<data>pluie</data>")


@pytest.mark.parametrize(
    "fields",
    [
        {},  # empty delta
        {"text": "Il", "finish_reason": "stop"},  # text and end together
        {"text": "Il", "tool_call": WEATHER_CALL},  # text and tool call together
    ],
)
def test_llm_delta_carries_exactly_one_thing(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LLMDelta(**fields)  # type: ignore[arg-type]


# --- LLMClient ------------------------------------------------------------------------


async def test_fake_llm_streams_text_then_stops() -> None:
    deltas = await _collect(FakeLLM("Il est midi.").stream_chat([ChatMessage("user", "Heure ?")]))

    assert "".join(d.text for d in deltas).strip() == "Il est midi."
    assert deltas[-1].finish_reason == "stop"
    assert all(d.finish_reason is None for d in deltas[:-1])


async def test_fake_llm_tool_calling_turn() -> None:
    llm = FakeLLM("Demain, pluie.", tool_calls=(WEATHER_CALL,))
    conversation = [ChatMessage("user", "Quel temps fera-t-il demain ?")]

    first = await _collect(llm.stream_chat(conversation))
    assert [d.tool_call for d in first if d.tool_call] == [WEATHER_CALL]
    assert first[-1].finish_reason == "tool_calls"

    conversation += [
        ChatMessage("assistant", tool_calls=(WEATHER_CALL,)),
        ChatMessage("tool", "<data>pluie, 9 °C</data>", tool_call_id="call_1"),
    ]
    second = await _collect(llm.stream_chat(conversation))
    assert "".join(d.text for d in second).strip() == "Demain, pluie."
    assert second[-1].finish_reason == "stop"
    assert len(llm.requests) == 2


async def test_fake_llm_reports_truncation() -> None:
    llm = FakeLLM("un deux trois quatre")
    deltas = await _collect(llm.stream_chat([ChatMessage("user", "Compte")], max_tokens=2))

    assert "".join(d.text for d in deltas).split() == ["un", "deux"]
    assert deltas[-1].finish_reason == "length"


async def test_fake_llm_rejects_empty_conversation() -> None:
    with pytest.raises(ValueError):
        await _collect(FakeLLM().stream_chat([]))


async def test_fake_llm_unavailable() -> None:
    with pytest.raises(EngineUnavailableError):
        await _collect(FakeLLM(available=False).stream_chat([ChatMessage("user", "Allô ?")]))


async def test_llm_stream_can_be_stopped_early() -> None:
    """Barge-in: the consumer stops reading and closes the stream."""
    stream = FakeLLM("un deux trois quatre").stream_chat([ChatMessage("user", "Compte")])
    first = await anext(stream)
    await stream.aclose()  # type: ignore[attr-defined]
    assert first.text.strip() == "un"


# --- Transcriber ----------------------------------------------------------------------


async def test_fake_transcriber_returns_detected_language() -> None:
    transcript = await FakeTranscriber("quelle heure est-il").transcribe(_tone(1.0), ["fr"])

    assert transcript == Transcript("quelle heure est-il", "fr", 1.0, 1.0)


async def test_fake_transcriber_silence_gives_empty_text() -> None:
    transcript = await FakeTranscriber("bonjour").transcribe(_silence(), ["fr"])

    assert transcript.text == ""
    assert transcript.confidence == 0.0


async def test_fake_transcriber_requires_capture_rate() -> None:
    with pytest.raises(ValueError):
        await FakeTranscriber().transcribe(_tone(rate=48_000), ["fr"])


async def test_fake_transcriber_requires_languages() -> None:
    with pytest.raises(ValueError):
        await FakeTranscriber().transcribe(_tone(), [])


async def test_fake_transcriber_unavailable() -> None:
    with pytest.raises(EngineUnavailableError):
        await FakeTranscriber(available=False).transcribe(_tone(), ["fr"])


async def test_fake_transcriber_session_gives_the_same_transcript() -> None:
    # ADR 0009: an engine without an incremental path buffers and transcribes at finish.
    transcriber = FakeTranscriber("quelle heure est-il")
    session = transcriber.open_session(["fr"])
    for start in range(0, 16_000, 320):
        session.feed(AudioChunk(_tone(1.0).samples[start : start + 320], CAPTURE_SAMPLE_RATE))

    assert isinstance(session, TranscriptionSession)
    assert await session.finish() == await transcriber.transcribe(_tone(1.0), ["fr"])


def test_fake_transcriber_session_requires_languages() -> None:
    with pytest.raises(ValueError):
        FakeTranscriber().open_session([])


def test_transcription_session_documents_units_and_errors() -> None:
    doc = " ".join(
        getattr(TranscriptionSession, name).__doc__ or ""
        for name in ("feed", "partial", "finish", "cancel")
    )
    assert "float32" in doc and "kHz" in doc
    assert "Raises" in doc and "EngineUnavailableError" in doc
    assert "ADR 0009" in (TranscriptionSession.__doc__ or "")


# --- Synthesizer ----------------------------------------------------------------------


async def test_fake_synthesizer_streams_mono_float32() -> None:
    chunks = [c async for c in FakeSynthesizer().synthesize("Il est midi.", "fr")]

    assert chunks
    assert all(c.samples.dtype == np.float32 and c.samples.ndim == 1 for c in chunks)
    assert {c.sample_rate for c in chunks} == {24_000}


async def test_fake_synthesizer_empty_text_gives_no_audio() -> None:
    assert [c async for c in FakeSynthesizer().synthesize("   ", "fr")] == []


async def test_fake_synthesizer_unsupported_language() -> None:
    with pytest.raises(UnsupportedLanguageError):
        [c async for c in FakeSynthesizer(languages=("fr",)).synthesize("Hallo", "nl")]


async def test_fake_synthesizer_unavailable() -> None:
    with pytest.raises(EngineUnavailableError):
        [c async for c in FakeSynthesizer(available=False).synthesize("Salut", "fr")]


# --- SpeakerEncoder -------------------------------------------------------------------


async def test_fake_speaker_encoder_is_normalised_and_deterministic() -> None:
    encoder = FakeSpeakerEncoder()
    first, again = await encoder.embed(_tone(hz=220)), await encoder.embed(_tone(hz=220))
    other = await encoder.embed(_tone(hz=330))

    assert first.shape == (encoder.dimension,) == (192,)
    assert first.dtype == np.float32
    assert abs(float(np.linalg.norm(first)) - 1.0) < 1e-5
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


async def test_fake_speaker_encoder_rejects_empty_or_wrong_rate() -> None:
    empty = AudioChunk(samples=np.zeros(0, dtype=np.float32), sample_rate=CAPTURE_SAMPLE_RATE)
    with pytest.raises(ValueError):
        await FakeSpeakerEncoder().embed(empty)
    with pytest.raises(ValueError):
        await FakeSpeakerEncoder().embed(_tone(rate=48_000))


async def test_fake_speaker_encoder_unavailable() -> None:
    with pytest.raises(EngineUnavailableError):
        await FakeSpeakerEncoder(available=False).embed(_tone())


# --- End to end -----------------------------------------------------------------------


async def test_fake_pipeline_round_trip() -> None:
    audio = _tone(1.0)
    transcript = await FakeTranscriber("quelle heure est-il").transcribe(audio, ["fr"])

    deltas = await _collect(
        FakeLLM("Il est midi.").stream_chat([ChatMessage("user", transcript.text)])
    )
    text = "".join(d.text for d in deltas)

    chunks = [c async for c in FakeSynthesizer().synthesize(text, transcript.lang)]
    assert chunks

    embedding = await FakeSpeakerEncoder().embed(audio)
    assert embedding.shape == (192,)


# --- Wake word (M1-07) ----------------------------------------------------------------


def test_the_fake_wake_word_detector_keeps_the_contract() -> None:
    from jarvis.backends.fake import FakeWakeWordDetector
    from jarvis.shared.engines import WakeWordDetector

    detector = FakeWakeWordDetector(level=0.1)  # the tone's RMS is 0.21
    assert isinstance(detector, WakeWordDetector)
    assert detector.frame_samples == 1280 and detector.word == "Jarvis"
    assert detector.score(_tone(0.08).samples) == 1.0
    assert detector.score(_silence(0.08).samples) == 0.0
    with pytest.raises(ValueError, match="1280"):
        detector.score(_silence(0.1).samples)
    detector.reset()
    assert (detector.frames, detector.resets) == (2, 1)
    doc = WakeWordDetector.score.__doc__ or ""
    assert "float32" in doc and "kHz" in doc and "ValueError" in doc
