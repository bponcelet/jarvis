"""Build engines from the configuration (tickets P-02, P-03, P-04).

Business code asks for a `Transcriber`, an `LLMClient` or a `Synthesizer`; which
implementation and which device it gets is decided here and in the backend, from the
configuration.
"""

from __future__ import annotations

from jarvis.backends.fake import FakeLLM, FakeSynthesizer, FakeTranscriber
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import EngineUnavailableError, LLMClient, Synthesizer, Transcriber


def make_synthesizer(config: JarvisConfig) -> Synthesizer:
    """Load the configured speech synthesis. Slow the first time (model download)."""
    if config.tts.backend == "fake":
        return FakeSynthesizer()
    from jarvis.backends.kokoro import KokoroSynthesizer

    return KokoroSynthesizer.load(config.tts)


def make_llm(config: JarvisConfig) -> LLMClient:
    """The configured chat model client. Fast: nothing is contacted until the first turn."""
    if config.llm.backend == "fake":
        return FakeLLM()
    from jarvis.backends.openai_compatible import OpenAICompatibleLLM

    return OpenAICompatibleLLM(config.llm)


def make_transcriber(config: JarvisConfig) -> Transcriber:
    """Load the configured speech-to-text engine. Slow (model load and warm-up)."""
    stt = config.stt
    if stt.backend == "fake":
        return FakeTranscriber()
    if stt.backend == "faster-whisper":
        # Imported here: the module is cheap, but its loader pulls in the voice extra.
        from jarvis.backends import faster_whisper

        return faster_whisper.FasterWhisperTranscriber.load(
            stt, hardware=config.hardware, load_model=faster_whisper.load_whisper_model
        )
    raise EngineUnavailableError(
        f"stt.backend {stt.backend!r} is not implemented yet (whisper.cpp comes with AMD, "
        "Mac and Vulkan support); use faster-whisper"
    )
