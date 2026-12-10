"""Whisper's confidence, with the real models (M1-14). Not run in CI: `uv run pytest -m model`.

`stt.min_confidence` must let real questions through and stop what Whisper makes up: the
name alone (Ben's session: "Jarvis." came back as "J'en revisse. La terre qui est pour
eux.") and unintelligible speech (here, speech played backwards). Two voices: Kokoro's
French voice and the Windows French voice, in memory only (AGENTS rule 4), with generated
room noise. Each case's confidence is printed (`-s`), to see the margins.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import jarvis.backends  # noqa: F401  (gives faster-whisper its empty `av`, ADR 0015)
from jarvis.services.fast_intents.stop import is_stop
from jarvis.shared.config import STTSettings, TTSSettings
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioChunk
from jarvis.shared.i18n import t
from jarvis.shared.resample import Resampler

pytestmark = pytest.mark.model
pytest.importorskip("faster_whisper", reason="needs the voice extra")
pytest.importorskip("onnxruntime", reason="needs the voice extra")

from jarvis.backends.faster_whisper import FasterWhisperTranscriber  # noqa: E402
from jarvis.backends.kokoro import KokoroSynthesizer  # noqa: E402

from .test_faster_whisper_model import french_speech  # noqa: E402

RATE = CAPTURE_SAMPLE_RATE
THRESHOLD = STTSettings().min_confidence
QUESTIONS = [
    json.loads(line)["input"]
    for line in (Path(__file__).parents[2] / "evals" / "latency" / "fr.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
][3::2]  # every other question of the latency suite, warm-ups left out
# Short replies, the likeliest to be heard as unsure ("Stop." scored 0.55).
SHORT = [
    "Oui.",
    "Non.",
    "Merci.",
    "D'accord.",
    "Cinq minutes.",
    "Oui, vas-y.",
    "Non merci.",
    "Encore.",
]


@pytest.fixture(scope="module")
def whisper() -> FasterWhisperTranscriber:
    prompts = {lang: t("stt.prompt", lang, name="Jarvis") for lang in ("fr", "en")}
    return FasterWhisperTranscriber.load(STTSettings(), hardware="nvidia-cuda", prompts=prompts)


@pytest.fixture(scope="module")
def kokoro() -> KokoroSynthesizer:
    return KokoroSynthesizer.load(TTSSettings())


async def kokoro_says(kokoro: KokoroSynthesizer, text: str) -> np.ndarray:
    parts = []
    async for chunk in kokoro.synthesize(text, "fr"):
        resampler = Resampler(chunk.sample_rate, RATE)
        parts.append(np.concatenate([resampler.process(chunk.samples), resampler.flush()]))
    return np.concatenate(parts).astype(np.float32)


def windows_says(text: str) -> np.ndarray:
    return french_speech(text).samples


def in_the_room(speech: np.ndarray, seed: int, before_s: float = 0.3, after_s: float = 0.6):
    rng = np.random.default_rng(seed)

    def room(n: int) -> np.ndarray:
        return (rng.standard_normal(n) * 0.003).astype(np.float32)

    return np.concatenate(
        [room(int(before_s * RATE)), speech + room(len(speech)), room(int(after_s * RATE))]
    )


async def heard(whisper: FasterWhisperTranscriber, audio: np.ndarray) -> tuple[str, float]:
    """As `jarvis talk` hears it: an incremental session fed 20 ms at a time."""
    session = whisper.open_session(["fr"])
    for start in range(0, len(audio), 320):
        session.feed(AudioChunk(audio[start : start + 320], RATE))
    transcript = await session.finish()
    return transcript.text, transcript.confidence


async def test_real_questions_are_sure_enough(
    whisper: FasterWhisperTranscriber, kokoro: KokoroSynthesizer
) -> None:
    scores = []
    for index, question in enumerate(QUESTIONS + SHORT):
        for voice, speech in (
            ("kokoro", await kokoro_says(kokoro, question)),
            ("windows", windows_says(question)),
        ):
            text, confidence = await heard(whisper, in_the_room(speech, index))
            print(f"{confidence:.3f} {voice:7s} {question!r} -> {text!r}")
            scores.append((confidence, voice, question, text))
    # A stop command is obeyed before the confidence is looked at ("Stop." scored 0.55).
    unsure = [s for s in scores if s[0] < THRESHOLD and not is_stop(s[3], "fr", "Jarvis")]
    assert unsure == [], f"real questions under {THRESHOLD}: {unsure}"


async def test_the_name_alone_and_garbled_speech_are_not_sure(
    whisper: FasterWhisperTranscriber, kokoro: KokoroSynthesizer
) -> None:
    cases = [
        ("kokoro name, then 0.8 s", in_the_room(await kokoro_says(kokoro, "Jarvis."), 1, 1.0, 0.8)),
        ("kokoro name, then 2 s", in_the_room(await kokoro_says(kokoro, "Jarvis."), 2, 1.0, 2.0)),
        ("windows name, then 0.8 s", in_the_room(windows_says("Jarvis."), 3, 1.0, 0.8)),
        ("windows name, then 2 s", in_the_room(windows_says("Jarvis."), 4, 1.0, 2.0)),
    ]
    for index, question in enumerate(QUESTIONS[:4]):
        backwards = (await kokoro_says(kokoro, question))[::-1].copy()
        cases.append((f"kokoro backwards {index}", in_the_room(backwards, 10 + index)))
        backwards = windows_says(question)[::-1].copy()
        cases.append((f"windows backwards {index}", in_the_room(backwards, 20 + index)))
    sure = []
    for what, audio in cases:
        text, confidence = await heard(whisper, audio)
        print(f"{confidence:.3f} {what} -> {text!r}")
        made_up = text and text.strip(" .!?").casefold() != "jarvis"  # the name is no question
        if made_up and confidence >= THRESHOLD:
            sure.append((what, text, confidence))
    assert sure == [], f"made-up text at or above {THRESHOLD}: {sure}"
