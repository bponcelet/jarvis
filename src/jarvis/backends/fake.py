"""Deterministic fake engines for tests: no network, GPU or microphone."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

import numpy as np
import numpy.typing as npt

from jarvis.shared.engines import (
    AudioChunk,
    ChatMessage,
    LLMDelta,
    ToolSpec,
    Transcript,
)


class FakeLLM:
    def __init__(self, reply: str = "D'accord.") -> None:
        self.reply = reply

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        for word in self.reply.split(" "):
            yield LLMDelta(text=word + " ")
        yield LLMDelta(finished=True)


class FakeTranscriber:
    def __init__(self, text: str = "bonjour", lang: str = "fr") -> None:
        self.text, self.lang = text, lang

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        lang = self.lang if self.lang in languages else languages[0]
        duration = len(audio.samples) / audio.sample_rate
        return Transcript(text=self.text, lang=lang, confidence=1.0, duration_s=duration)


class FakeSynthesizer:
    sample_rate = 24000

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        n = int(self.sample_rate * 0.05 * max(1, len(text.split())))
        yield AudioChunk(samples=np.zeros(n, dtype=np.float32), sample_rate=self.sample_rate)


class FakeSpeakerEncoder:
    @property
    def dimension(self) -> int:
        return 192

    async def embed(self, audio: AudioChunk) -> npt.NDArray[np.float32]:
        vec = np.ones(self.dimension, dtype=np.float32)
        return vec / np.linalg.norm(vec)
