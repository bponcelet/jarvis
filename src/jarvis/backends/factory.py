"""Build engines from the configuration (tickets P-02, P-03, P-04).

Business code asks for a `Transcriber`, an `LLMClient` or a `Synthesizer`; which
implementation and which device it gets is decided here and in the backend, from the
configuration.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from jarvis.backends.fake import (
    FakeEchoCanceller,
    FakeLLM,
    FakeSpeakerEncoder,
    FakeSynthesizer,
    FakeTranscriber,
    FakeVoiceActivityDetector,
)
from jarvis.shared.config import JarvisConfig, ToolSettings
from jarvis.shared.engines import (
    EchoCanceller,
    Embedder,
    EmbeddingRole,
    EngineUnavailableError,
    LLMClient,
    SpeakerEncoder,
    Synthesizer,
    Transcriber,
    VoiceActivityDetector,
    WakeWordDetector,
)
from jarvis.shared.i18n import load_catalog, t


def make_synthesizer(config: JarvisConfig) -> Synthesizer:
    """Load the configured speech synthesis. Slow the first time (model download)."""
    if config.tts.backend == "fake":
        return FakeSynthesizer()
    from jarvis.backends.kokoro import KokoroSynthesizer

    return KokoroSynthesizer.load(config.tts)


def speaker_model_id(config: JarvisConfig) -> str:
    """The model id the configured encoder gives its voiceprints, without loading it."""
    if config.speaker_id.backend == "fake":
        return FakeSpeakerEncoder().model_id
    from jarvis.backends import wespeaker_onnx

    return wespeaker_onnx.model_id(config.speaker_id.model_sha256)


def make_speaker_encoder(config: JarvisConfig) -> SpeakerEncoder:
    """Load the speaker encoder (M3-02). Slow the first time (model download)."""
    if config.speaker_id.backend == "fake":
        return FakeSpeakerEncoder()
    from jarvis.backends.wespeaker_onnx import WespeakerEncoder

    return WespeakerEncoder.load(config.speaker_id)


def make_llm(config: JarvisConfig) -> LLMClient:
    """The configured chat model client. Fast: nothing is contacted until the first turn."""
    if config.llm.backend == "fake":
        return FakeLLM()
    from jarvis.backends.openai_compatible import OpenAICompatibleLLM

    return OpenAICompatibleLLM(config.llm)


def make_transcriber(config: JarvisConfig) -> Transcriber:
    """Load the configured speech-to-text engine. Slow (model load and warm-up).

    The engine is given, per language, a sentence with the assistant's name, so that it
    writes the name as configured (M1-05).
    """
    stt = config.stt
    prompts = _name_prompts(config)
    if stt.backend == "fake":
        return FakeTranscriber(prompts=prompts)
    if stt.backend == "faster-whisper":
        # Imported here: the module is cheap, but its loader pulls in the voice extra.
        from jarvis.backends import faster_whisper

        return faster_whisper.FasterWhisperTranscriber.load(
            stt,
            hardware=config.hardware,
            load_model=faster_whisper.load_whisper_model,
            prompts=prompts,
        )
    raise EngineUnavailableError(
        f"stt.backend {stt.backend!r} is not implemented yet (whisper.cpp comes with AMD, "
        "Mac and Vulkan support); use faster-whisper"
    )


def make_voice_activity_detector(config: JarvisConfig) -> VoiceActivityDetector:
    """Load the voice activity detector that ends utterances in `audio.mode: voice` (M1-06)."""
    if config.audio.vad == "fake":
        return FakeVoiceActivityDetector()
    from jarvis.backends.silero import SileroVoiceActivityDetector

    return SileroVoiceActivityDetector.load()


def make_echo_canceller(config: JarvisConfig) -> EchoCanceller | None:
    """Load the echo canceller of `audio.echo_cancellation` (M1-13); None when off."""
    if config.audio.echo_cancellation == "off":
        return None
    if config.audio.echo_cancellation == "fake":
        return FakeEchoCanceller()
    from jarvis.backends.livekit_aec import LiveKitEchoCanceller

    return LiveKitEchoCanceller.load()


def make_wake_word_detector(config: JarvisConfig) -> WakeWordDetector | None:
    """Load our wake-word model and the speech embedding it reads (M1-07); None when off.

    Raises `EngineUnavailableError` if either file is missing.
    """
    settings = config.wake_word
    if not settings.enabled:
        return None
    from pathlib import Path

    from jarvis.backends.speech_embedding import SpeechEmbedder
    from jarvis.wakeword.detector import StreamingWakeWord
    from jarvis.wakeword.model import WakeWordModel

    if not Path(settings.model_path).is_file():
        raise EngineUnavailableError(
            f"no wake-word model at {settings.model_path}: train it with "
            "`uv run python -m jarvis.wakeword train`, or set wake_word.enabled: false"
        )
    embedder = SpeechEmbedder.load(settings.embedding_path, threads=1)
    return StreamingWakeWord(embedder, WakeWordModel.load(Path(settings.model_path)))


def _name_prompts(config: JarvisConfig) -> dict[str, str]:
    """Per enabled language, its sentence with the assistant's name (M1-05).

    A language without its own sentence gets none: another language's sentence would push
    Whisper towards that language.
    """
    name = config.assistant_name.strip()
    if not name:
        return {}
    return {
        lang: t("stt.prompt", lang, name=name)
        for lang in config.languages
        if "stt.prompt" in load_catalog(lang)
    }


def make_embedder(config: JarvisConfig) -> Embedder | None:
    """The text embedder that chooses the tools of a turn (M2-01); None when off.

    The model loads at its first use: with no more tools than `tools.max_per_turn`,
    nothing is chosen and it never loads.
    """
    if config.tools.embedder == "none":
        return None
    return _LazyEmbedder(config.tools)


class _LazyEmbedder:
    """Loads once, in one shared task: a turn cancelled during the load (barge-in) does
    not start a second one. A load that failed is not retried in this run: offline,
    each turn would otherwise wait for a download attempt (review of M2-01)."""

    def __init__(self, settings: ToolSettings) -> None:
        self._settings = settings
        self._load: asyncio.Task[Embedder] | None = None

    async def embed(self, texts: Sequence[str], role: EmbeddingRole) -> npt.NDArray[np.float32]:
        if self._load is None:
            from jarvis.backends.onnx_embedder import OnnxEmbedder

            self._load = asyncio.ensure_future(asyncio.to_thread(OnnxEmbedder.load, self._settings))
        embedder = await asyncio.shield(self._load)
        return await embedder.embed(texts, role)
