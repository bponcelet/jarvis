"""faster-whisper with the real model (P-02, P-02b). Not run in CI: `uv run pytest -m model`.

Needs the voice extra, the model (downloaded on first run, ~1.6 GB) and, for the
latency test, an NVIDIA GPU with the cuda extra. French speech comes from the Windows
speech synthesizer, streamed into memory: no audio file (AGENTS rule 4). Latency on
real voices is measured with `uv run jarvis listen`.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import logging
import re
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from jarvis.shared.config import STTSettings
from jarvis.shared.engines import AudioChunk
from jarvis.shared.i18n import t

pytestmark = pytest.mark.model
import jarvis.backends  # noqa: E402, F401  (gives faster-whisper its empty `av`, M1-11)

pytest.importorskip("faster_whisper", reason="needs the voice extra")

from jarvis.backends.faster_whisper import FasterWhisperTranscriber  # noqa: E402

PHRASES = [
    "Bonjour Jarvis, quel temps fera-t-il demain matin à Bruxelles ?",
    "Rappelle-moi d'acheter du pain et du lait en rentrant ce soir, s'il te plaît.",
    "Mets une minuterie de dix minutes pour les pâtes et préviens-moi quand c'est prêt.",
]

# Speaks with the French SAPI voice into a memory stream; prints raw 16 kHz PCM as base64.
SAY = """
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -eq 'fr-FR' } |
    Select-Object -First 1
if (-not $voice) { exit 3 }
$s.SelectVoice($voice.VoiceInfo.Name)
$ms = New-Object System.IO.MemoryStream
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToAudioStream($ms, $fmt)
$s.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{text}')))
[Console]::Out.Write([Convert]::ToBase64String($ms.ToArray()))
"""


def french_speech(text: str) -> AudioChunk:
    if sys.platform != "win32":
        pytest.skip("French speech comes from the Windows speech synthesizer")
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", SAY.replace("{text}", encoded)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("no French Windows voice installed")
    pcm = np.frombuffer(base64.b64decode(result.stdout), dtype=np.int16)
    return AudioChunk((pcm.astype(np.float32) / 32768).astype(np.float32), 16_000)


@pytest.fixture(scope="module")
def gpu() -> FasterWhisperTranscriber:
    # As Jarvis loads it, with the name sentence (M1-05): Whisper tends to repeat its prompt
    # on silence and noise, which the test below would catch.
    prompts = {lang: t("stt.prompt", lang, name="Jarvis") for lang in ("fr", "en")}
    transcriber = FasterWhisperTranscriber.load(
        STTSettings(), hardware="nvidia-cuda", prompts=prompts
    )
    if transcriber.device != "cuda":
        pytest.skip("CUDA unavailable: see the warning above")
    return transcriber


@pytest.mark.parametrize("seed", [0, 1])
async def test_silence_and_noise_give_no_invented_text(
    gpu: FasterWhisperTranscriber, seed: int
) -> None:
    # Unfiltered, the model answers "Sous-titrage ST' 501" to silence and "C'est parti." to
    # this noise. Near-silence avoids the all-zeros shortcut.
    rng = np.random.default_rng(seed)
    for level in (1e-5, 0.01):
        audio = AudioChunk(rng.normal(0, level, 16_000 * 5).astype(np.float32), 16_000)
        for languages in (["fr"], ["fr", "en"]):
            transcript = await gpu.transcribe(audio, languages)
            assert transcript.text == "", (level, languages)
            assert transcript.confidence == 0.0


async def test_five_seconds_of_french_in_under_300_ms(
    gpu: FasterWhisperTranscriber, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    timings = []
    for phrase in PHRASES:
        audio = french_speech(phrase)
        assert 4.0 <= audio.duration_s <= 6.0
        for _ in range(5):
            started = time.perf_counter()
            transcript = await gpu.transcribe(audio, ["fr"])
            timings.append((time.perf_counter() - started) * 1000)
        assert transcript.lang == "fr" and transcript.confidence > 0.5
        words = set(phrase.lower().replace(",", "").split())
        heard = set(transcript.text.lower().replace(",", "").split())
        assert len(words & heard) >= 0.7 * len(words), transcript.text

    median = statistics.median(timings)
    print(f"\n5 s of French on the GPU: median {median:.0f} ms, max {max(timings):.0f} ms")
    assert median < 300
    assert any("transcribed" in r.getMessage() for r in caplog.records)  # latency is logged


async def test_detection_picks_french_among_enabled_languages(
    gpu: FasterWhisperTranscriber,
) -> None:
    transcript = await gpu.transcribe(french_speech(PHRASES[0]), ["nl", "en", "fr"])
    assert transcript.lang == "fr"


async def test_cpu_fallback_still_transcribes() -> None:
    cpu = FasterWhisperTranscriber.load(STTSettings(), hardware="cpu")
    assert cpu.device == "cpu"

    started = time.perf_counter()
    transcript = await cpu.transcribe(french_speech(PHRASES[1]), ["fr"])
    print(f"\n5 s of French on the CPU: {(time.perf_counter() - started) * 1000:.0f} ms")
    assert "pain" in transcript.text.lower()


# --- Incremental transcription (ticket P-02b, ADR 0009) --------------------------------------

# Two clauses each, joined by a pause as people make when they speak.
CLAUSES = [
    ("Rappelle-moi d'acheter du pain.", "Et du lait ce soir, s'il te plaît."),
    ("Mets une minuterie de dix minutes.", "Et préviens-moi quand les pâtes sont prêtes."),
    ("Bonjour Jarvis.", "Quel temps fera-t-il demain matin à Bruxelles ?"),
    ("Allume la lumière du salon.", "Et baisse un peu le chauffage de la cuisine."),
]
IDLE_S = 3.0  # the GPU drops to its idle state between utterances (ADR 0009)


def spoken_with_pause(first: str, second: str, pause_s: float = 0.45) -> AudioChunk:
    room = np.random.default_rng(0).normal(0, 1e-4, int(16_000 * pause_s)).astype(np.float32)
    samples = np.concatenate([french_speech(first).samples, room, french_speech(second).samples])
    return AudioChunk(samples.astype(np.float32), 16_000)


async def say_live(gpu: FasterWhisperTranscriber, audio: AudioChunk) -> tuple[str, float]:
    """Idle, then feed 20 ms blocks in real time; returns the text and the final-pass time."""
    await asyncio.sleep(IDLE_S)
    session = gpu.open_session(["fr"])
    for start in range(0, len(audio.samples), 320):
        session.feed(AudioChunk(audio.samples[start : start + 320], 16_000))
        await asyncio.sleep(0.02)
    released = time.perf_counter()
    transcript = await session.finish()
    return transcript.text, (time.perf_counter() - released) * 1000


def normalised_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def adjacent_repeats(words: list[str]) -> int:
    return sum(a == b for a, b in itertools.pairwise(words))


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    """Word-level edit distance (substitutions, insertions, deletions)."""
    row = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, hyp in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ref != hyp))
    return row[-1]


async def test_final_pass_after_idle_is_under_300_ms(
    gpu: FasterWhisperTranscriber, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    timings = []
    for first, second in CLAUSES:
        audio = spoken_with_pause(first, second)
        assert 3.5 <= audio.duration_s <= 6.5, audio.duration_s
        for _ in range(2):
            _, final_ms = await say_live(gpu, audio)
            timings.append(final_ms)

    median = statistics.median(timings)
    print(
        f"\nIncremental, after {IDLE_S:.0f} s idle: final pass median {median:.0f} ms, "
        f"max {max(timings):.0f} ms ({', '.join(f'{t:.0f}' for t in timings)})"
    )
    assert median < 300
    assert any("incrementally" in r.getMessage() for r in caplog.records)  # logged


async def test_incremental_text_matches_a_single_pass(gpu: FasterWhisperTranscriber) -> None:
    errors = total = 0
    for first, second in CLAUSES:
        audio = spoken_with_pause(first, second)
        incremental, _ = await say_live(gpu, audio)
        whole = (await gpu.transcribe(audio, ["fr"])).text
        reference, hypothesis = normalised_words(whole), normalised_words(incremental)
        print(f"\n  single pass: {whole}\n  incremental: {incremental}")
        errors += word_errors(reference, hypothesis)
        total += len(reference)
        # A word repeated at a commit point shows up as the same word twice in a row.
        assert adjacent_repeats(hypothesis) <= adjacent_repeats(reference), incremental

    print(f"\nWord differences: {errors}/{total} = {errors / total:.1%}")
    assert errors / total <= 0.05
