"""faster-whisper with the real model (ticket P-02). Not run in CI: `uv run pytest -m model`.

Needs the voice extra, the model (downloaded on first run, ~1.6 GB) and, for the
latency test, an NVIDIA GPU with the cuda extra. French speech comes from the Windows
speech synthesizer, streamed into memory: no audio file (AGENTS rule 4). Latency on
real voices is measured with `uv run jarvis listen`.
"""

from __future__ import annotations

import base64
import logging
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from jarvis.shared.config import STTSettings
from jarvis.shared.engines import AudioChunk

pytestmark = pytest.mark.model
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
    transcriber = FasterWhisperTranscriber.load(STTSettings(), hardware="nvidia-cuda")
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
