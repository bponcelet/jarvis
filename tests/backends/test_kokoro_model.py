"""Kokoro with the real model and the real espeak-ng program (P-04). Not run in CI.

`uv run pytest -m model tests/backends/test_kokoro_model.py -s`. Needs the voice extra,
espeak-ng installed (ADR 0011) and the Kokoro files (downloaded on first run, ~100 MB).
Intelligibility is checked by Whisper: what Kokoro says must be heard back. Speech stays
in memory (AGENTS rule 4).
"""

from __future__ import annotations

import re
import statistics
import time

import numpy as np
import pytest

from jarvis.shared.config import STTSettings, TTSSettings
from jarvis.shared.engines import AudioChunk, EngineUnavailableError, Transcriber

pytestmark = pytest.mark.model
pytest.importorskip("onnxruntime", reason="needs the voice extra")

from jarvis.backends.kokoro import (  # noqa: E402
    SAMPLE_RATE,
    EspeakPhonemizer,
    KokoroSynthesizer,
    _vocab,
    find_espeak,
)

SENTENCES = [
    "Bonjour Ben, il est dix heures et quart.",
    "Demain, il fera beau à Bruxelles : vingt-deux degrés, avec un peu de vent.",
    "J'ai ajouté « acheter du pain » à ta liste de courses.",
    "Tu veux que je te le rappelle ce soir ?",
]
# Whisper writes numbers as digits ("10h15"): its check uses sentences without them.
HEARD = [
    "Bonjour Ben, le café est prêt.",
    "Demain, il y aura du soleil à Bruxelles, avec un peu de vent.",
    "J'ai ajouté « acheter du pain » à ta liste de courses.",
    "Tu veux que je te le rappelle ce soir ?",
]
# First clauses as the sentence splitter sends them: what the family waits for.
FIRST_CLAUSES = ["D'accord.", "Il est dix heures et quart.", "Demain, il fera beau à Bruxelles,"]
MODEL_FILES = ["onnx/model_quantized.onnx", "onnx/model.onnx"]


@pytest.fixture(scope="module")
def espeak() -> EspeakPhonemizer:
    try:
        return EspeakPhonemizer(find_espeak())
    except EngineUnavailableError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module", params=MODEL_FILES)
def synthesizer(request: pytest.FixtureRequest, espeak: EspeakPhonemizer) -> KokoroSynthesizer:
    settings = TTSSettings(voice="ff_siwis", model_file=request.param)
    return KokoroSynthesizer.load(settings, phonemizer=espeak)


async def speak(synthesizer: KokoroSynthesizer, text: str) -> tuple[np.ndarray, float]:
    """All samples of `text` and the milliseconds to its first chunk."""
    started, first_ms, chunks = time.perf_counter(), 0.0, []
    async for chunk in synthesizer.synthesize(text, "fr"):
        first_ms = first_ms or (time.perf_counter() - started) * 1000
        chunks.append(chunk.samples)
    return np.concatenate(chunks), first_ms


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def test_french_phonemes_are_all_in_kokoros_vocabulary(espeak: EspeakPhonemizer) -> None:
    from huggingface_hub import hf_hub_download

    vocab = _vocab(hf_hub_download(TTSSettings().model, "tokenizer.json"))
    for sentence in SENTENCES:
        phonemes = espeak(sentence, "fr")
        assert set(phonemes) <= set(vocab), (sentence, set(phonemes) - set(vocab))
        assert phonemes.count(",") == sentence.count(","), phonemes  # punctuation kept


async def test_first_clause_is_ready_in_under_400_ms_on_the_cpu(
    synthesizer: KokoroSynthesizer,
) -> None:
    await speak(synthesizer, "Bonjour.")  # the voice table is loaded once
    timings = []
    for clause in FIRST_CLAUSES:
        for _ in range(3):
            samples, first_ms = await speak(synthesizer, clause)
            timings.append(first_ms)
        assert 0.5 < len(samples) / SAMPLE_RATE < 5.0
    median = statistics.median(timings)
    model_file = synthesizer._settings.model_file
    print(f"\n{model_file}: first clause median {median:.0f} ms, max {max(timings):.0f} ms")
    if model_file == TTSSettings().model_file:  # the full model is measured, not required
        assert median < 400


@pytest.fixture(scope="module")
def whisper() -> Transcriber:
    import jarvis.backends  # noqa: F401  (gives faster-whisper its empty `av`, M1-11)

    pytest.importorskip("faster_whisper", reason="needs the voice extra")
    from jarvis.backends.faster_whisper import FasterWhisperTranscriber

    return FasterWhisperTranscriber.load(STTSettings(), hardware="nvidia-cuda")


async def test_speech_is_understood_by_whisper(
    synthesizer: KokoroSynthesizer, whisper: Transcriber
) -> None:
    errors = total = 0
    for sentence in HEARD:
        samples, _ = await speak(synthesizer, sentence)
        assert 0.1 < float(np.abs(samples).max()) <= 1.0  # audible, not clipped
        at_16k = np.interp(
            np.arange(0, len(samples), SAMPLE_RATE / 16_000), np.arange(len(samples)), samples
        ).astype(np.float32)
        transcript = await whisper.transcribe(AudioChunk(at_16k, 16_000), ["fr"])
        said, heard = words(sentence), words(transcript.text)
        errors += len(set(said) - set(heard))
        total += len(said)
        print(f"\n  {synthesizer._settings.model_file}: {transcript.text}")
    print(f"  words missed: {errors}/{total}")
    assert errors <= 0.1 * total
