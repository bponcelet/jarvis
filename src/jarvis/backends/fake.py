"""Deterministic fake engines for tests: no network, GPU or microphone.

Each fake follows the contract in `jarvis.shared.engines`, including its errors,
so business code can be tested against failures as well as successes.
Pass `available=False` to make an engine raise `EngineUnavailableError`.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from jarvis.shared.buffered_session import BufferedSession
from jarvis.shared.engines import (
    CAPTURE_SAMPLE_RATE,
    AudioChunk,
    ChatMessage,
    EmbeddingRole,
    EngineUnavailableError,
    LLMDelta,
    ToolCallRequest,
    ToolSpec,
    Transcript,
    UnsupportedLanguageError,
    require_capture_rate,
)


class FakeLLM:
    """Scripted model.

    If `tool_calls` is given, a turn whose last message is not a tool result gets
    those calls (finish reason "tool_calls"); otherwise the model streams `reply`
    word by word, one word per token, and stops ("stop", or "length" when
    `max_tokens` is reached). Every conversation received is kept in `requests`, and the
    names of the tools offered with it in `offered`.
    """

    def __init__(
        self,
        reply: str = "D'accord.",
        *,
        tool_calls: Sequence[ToolCallRequest] = (),
        available: bool = True,
    ) -> None:
        self.reply = reply
        self.tool_calls = tuple(tool_calls)
        self.available = available
        self.requests: list[list[ChatMessage]] = []
        self.offered: list[list[str]] = []

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        if not self.available:
            raise EngineUnavailableError("fake LLM is unavailable")
        if not messages:
            raise ValueError("the conversation is empty")
        self.requests.append(list(messages))
        self.offered.append([tool.name for tool in tools])

        if self.tool_calls and messages[-1].role != "tool":
            for call in self.tool_calls:
                yield LLMDelta(tool_call=call)
            yield LLMDelta(finish_reason="tool_calls")
            return

        for index, word in enumerate(self.reply.split()):
            if index >= max_tokens:
                yield LLMDelta(finish_reason="length")
                return
            yield LLMDelta(text=word + " ")
        yield LLMDelta(finish_reason="stop")


class FakeTranscriber:
    """Returns `text` for any non-silent audio, in `lang` if enabled."""

    def __init__(
        self,
        text: str = "bonjour",
        lang: str = "fr",
        *,
        available: bool = True,
        prompts: Mapping[str, str] | None = None,
    ) -> None:
        self.text, self.lang, self.available = text, lang, available
        self.confidence = 1.0  # what Whisper would give the text (M1-14)
        # What a real engine would be told, per language; blank ones dropped as it does.
        self.prompts = {
            lang: text.strip() for lang, text in (prompts or {}).items() if text.strip()
        }

    def open_session(self, languages: Sequence[str]) -> BufferedSession:
        return BufferedSession(self, languages)

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        if not self.available:
            raise EngineUnavailableError("fake transcriber is unavailable")
        if not languages:
            raise ValueError("at least one language must be enabled")
        require_capture_rate(audio)

        lang = self.lang if self.lang in languages else languages[0]
        if not np.any(audio.samples):
            return Transcript(text="", lang=lang, confidence=0.0, duration_s=audio.duration_s)
        return Transcript(
            text=self.text, lang=lang, confidence=self.confidence, duration_s=audio.duration_s
        )


class FakeSynthesizer:
    """Streams one chunk of silence (50 ms) per word, at Kokoro's 24 kHz."""

    sample_rate = 24_000

    def __init__(self, languages: Sequence[str] = ("fr", "en"), *, available: bool = True) -> None:
        self.languages, self.available = tuple(languages), available

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        if not self.available:
            raise EngineUnavailableError("fake synthesizer is unavailable")
        if lang not in self.languages:
            raise UnsupportedLanguageError(f"no fake voice for {lang!r}")
        for _word in text.split():
            samples = np.zeros(self.sample_rate // 20, dtype=np.float32)
            yield AudioChunk(samples=samples, sample_rate=self.sample_rate)


class FakeSpeakerEncoder:
    """A "voice" is a tone pattern: its strongest frequency, to the nearest 25 Hz, picks
    a fixed vector. Two utterances of one generated voice (another phase, length or a
    little noise) get the same vector; another pitch gets another one (M3-02)."""

    def __init__(self, *, available: bool = True) -> None:
        self.available = available

    @property
    def dimension(self) -> int:
        return 192

    @property
    def model_id(self) -> str:
        return "fake-pitch-1"

    async def embed(self, audio: AudioChunk) -> npt.NDArray[np.float32]:
        if not self.available:
            raise EngineUnavailableError("fake speaker encoder is unavailable")
        require_capture_rate(audio)
        if audio.samples.size == 0:
            raise ValueError("cannot embed empty audio")

        return voice_vector(pitch(audio.samples), self.dimension)


def pitch(samples: npt.NDArray[np.float32], rate: int = CAPTURE_SAMPLE_RATE) -> int:
    """The strongest frequency of `samples`, to the nearest 25 Hz: a fake voice's id."""
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64) - float(samples.mean())))
    strongest = float(np.argmax(spectrum)) * rate / max(len(samples), 1)
    return round(strongest / 25.0) * 25


def voice_vector(voice: int, dimension: int = 192) -> npt.NDArray[np.float32]:
    """The fixed unit vector of the fake voice `voice`."""
    seed = int.from_bytes(hashlib.sha256(str(voice).encode()).digest()[:8], "little")
    vector = np.random.default_rng(seed).standard_normal(dimension)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


class FakeWakeWordDetector:
    """Hears a loud frame as the name: 1.0 when a frame's RMS is above `level`.

    Frames of 1280 samples, like the real detector; counts the frames scored and resets.
    """

    frame_samples = 1280
    word = "Jarvis"
    threshold = 0.5

    def __init__(self, level: float = 0.5) -> None:
        self.level = level
        self.frames = 0
        self.resets = 0

    def score(self, frame: npt.NDArray[np.float32]) -> float:
        if len(frame) != self.frame_samples:
            raise ValueError(f"expected {self.frame_samples} samples, got {len(frame)}")
        self.frames += 1
        return 1.0 if float(np.sqrt(np.mean(np.square(frame)))) > self.level else 0.0

    def reset(self) -> None:
        self.resets += 1


class FakeEchoCanceller:
    """Removes `gain` times the reference played `delay` samples earlier, so that a test can
    model an exact echo (M1-13). Keeps only the reference still to be used."""

    def __init__(self, *, delay: int = 0, gain: float = 0.0) -> None:
        self.delay = delay
        self.gain = gain
        self.played = np.zeros(0, np.float32)  # starts at sample `self._first` of the stream
        self.references = 0
        self.heard = 0
        self._first = 0

    def reference(self, samples: npt.NDArray[np.float32]) -> None:
        self.references += 1
        self.played = np.concatenate((self.played, samples.astype(np.float32)))

    def cancel(self, samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        start = self.heard - self.delay - self._first  # index of the echo in `played`
        echo = np.zeros(len(samples), np.float32)
        lo, hi = max(start, 0), min(start + len(samples), len(self.played))
        if hi > lo:
            echo[lo - start : hi - start] = self.played[lo:hi]
        self.heard += len(samples)
        keep = max(self.heard - self.delay - self._first, 0)  # what the next call starts at
        drop = min(keep, len(self.played))
        self.played, self._first = self.played[drop:], self._first + drop
        return (samples - self.gain * echo).astype(np.float32)


class FakeVoiceActivityDetector:
    """Hears energy, not speech: a frame is speech (1.0) when its RMS is above `level`.

    Frames of 512 samples, like Silero; counts the frames scored and the resets.
    """

    frame_samples = 512

    def __init__(self, level: float = 0.02) -> None:
        self.level = level
        self.frames = 0
        self.resets = 0

    def probability(self, frame: npt.NDArray[np.float32]) -> float:
        if len(frame) != self.frame_samples:
            raise ValueError(f"expected {self.frame_samples} samples, got {len(frame)}")
        self.frames += 1
        return 1.0 if float(np.sqrt(np.mean(np.square(frame)))) > self.level else 0.0

    def reset(self) -> None:
        self.resets += 1


if TYPE_CHECKING:
    # mypy checks full signatures here; `isinstance` on the protocols only checks names.
    from jarvis.shared.engines import (
        LLMClient,
        SpeakerEncoder,
        Synthesizer,
        Transcriber,
        VoiceActivityDetector,
        WakeWordDetector,
    )

    _llm: LLMClient = FakeLLM()
    _transcriber: Transcriber = FakeTranscriber()
    _synthesizer: Synthesizer = FakeSynthesizer()
    _speaker_encoder: SpeakerEncoder = FakeSpeakerEncoder()
    _wake_word: WakeWordDetector = FakeWakeWordDetector()
    _vad: VoiceActivityDetector = FakeVoiceActivityDetector()


class FakeEmbedder:
    """Bag of words hashed into `dimension` slots: texts sharing words are near.

    Words are compared without case; the role changes nothing. `calls` counts the
    batches embedded.
    """

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension
        self.calls = 0

    async def embed(self, texts: Sequence[str], role: EmbeddingRole) -> npt.NDArray[np.float32]:
        self.calls += 1
        rows = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in zip(rows, texts, strict=True):
            for word in re.findall(r"\w+", text.casefold()):
                row[zlib.crc32(word.encode()) % self.dimension] += 1.0
            norm = float(np.linalg.norm(row))
            if norm:
                row /= norm
        return rows


if TYPE_CHECKING:
    from jarvis.shared.engines import Embedder

    _embedder: Embedder = FakeEmbedder()
