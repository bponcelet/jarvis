"""Build engines from the configuration (tickets P-02, P-03, P-04).

Business code asks for a `Transcriber`, an `LLMClient` or a `Synthesizer`; which
implementation and which device it gets is decided here and in the backend, from the
configuration.
"""

from __future__ import annotations

from jarvis.backends.fake import (
    FakeLLM,
    FakeSynthesizer,
    FakeTranscriber,
    FakeVoiceActivityDetector,
)
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import (
    EngineUnavailableError,
    LLMClient,
    Synthesizer,
    Transcriber,
    VoiceActivityDetector,
)
from jarvis.shared.i18n import load_catalog, t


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
