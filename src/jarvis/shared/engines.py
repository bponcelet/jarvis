"""Hardware-independent engine interfaces (ADR 0002).

Business code only depends on these protocols. Implementations live in
`jarvis.backends` and are the only place allowed to know about CUDA, ROCm,
Metal or any other vendor-specific runtime.

Audio convention everywhere: mono, float32 samples in [-1.0, 1.0].
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

AudioArray = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """A block of mono float32 audio."""

    samples: AudioArray
    sample_rate: int


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    lang: str
    confidence: float
    duration_s: float


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool offered to the model for one turn (JSON Schema parameters)."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LLMDelta:
    """One streamed piece of the model's answer: text, or a tool call request."""

    text: str = ""
    tool_name: str | None = None
    tool_arguments: str | None = None  # JSON string, accumulated by the caller
    tool_call_id: str | None = None
    finished: bool = False


@runtime_checkable
class LLMClient(Protocol):
    """Chat model behind an OpenAI-compatible API (Ollama, llama.cpp, vLLM)."""

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        """Stream the answer. Raises `EngineUnavailableError` if the server is unreachable."""
        ...


@runtime_checkable
class Transcriber(Protocol):
    """Speech-to-text (faster-whisper, whisper.cpp...)."""

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        """Transcribe one utterance. `languages` restricts detection to the household's
        enabled languages; the detected one is returned in `Transcript.lang`."""
        ...


@runtime_checkable
class Synthesizer(Protocol):
    """Text-to-speech (Kokoro...)."""

    def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        """Stream audio for one sentence. Callers split text into sentences."""
        ...


@runtime_checkable
class SpeakerEncoder(Protocol):
    """Speaker embedding (ECAPA-TDNN...) used to identify family members."""

    @property
    def dimension(self) -> int: ...

    async def embed(self, audio: AudioChunk) -> npt.NDArray[np.float32]:
        """Return an L2-normalised embedding of length `dimension`."""
        ...


class EngineUnavailableError(RuntimeError):
    """An engine (model server, GPU runtime, audio device) cannot be reached."""
