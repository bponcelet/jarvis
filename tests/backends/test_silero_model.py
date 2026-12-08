"""End of speech with the real Silero model, on speech synthesized by Kokoro (M1-06).

`uv run pytest -m model tests/backends/test_silero_model.py -s`. Needs the voice extra
and espeak-ng (ADR 0011). Not run in CI. The speech is generated in memory, never recorded
(AGENTS rule 4, ADR 0013).
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.shared.config import AudioSettings, TTSSettings
from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioChunk, EngineUnavailableError
from jarvis.shared.resample import resample

pytestmark = pytest.mark.model
pytest.importorskip("onnxruntime", reason="needs the voice extra")

from jarvis.backends.kokoro import EspeakPhonemizer, KokoroSynthesizer, find_espeak  # noqa: E402
from jarvis.backends.silero import SileroVoiceActivityDetector  # noqa: E402
from jarvis.satellite.capture import Recording  # noqa: E402
from jarvis.satellite.end_of_speech import EndOfSpeech, make_capture  # noqa: E402

RATE = CAPTURE_SAMPLE_RATE
BLOCK = 160  # 10 ms, as the sound card delivers it
QUESTIONS = [
    "Quelle heure est-il ?",
    "Mets un minuteur de dix minutes pour les pâtes.",
    "Demain, à Bruxelles, il va pleuvoir ou pas ?",
    "Retiens que Moustache mange à sept heures.",
    "Stop.",
]


@pytest.fixture(scope="module")
def synthesizer() -> KokoroSynthesizer:
    try:
        phonemizer = EspeakPhonemizer(find_espeak())
    except EngineUnavailableError as exc:
        pytest.skip(str(exc))
    return KokoroSynthesizer.load(TTSSettings(voice="ff_siwis"), phonemizer=phonemizer)


async def say(synthesizer: KokoroSynthesizer, text: str) -> np.ndarray:
    chunks = [chunk async for chunk in synthesizer.synthesize(text, "fr")]
    audio = AudioChunk(np.concatenate([c.samples for c in chunks]), chunks[0].sample_rate)
    return resample(audio, RATE).samples


def voice_end(audio: np.ndarray, level: float = 0.003) -> int:
    """The last sample of the voice: where it fades to -50 dB (Kokoro pads with near silence).

    A syllable's end fades over 20 to 50 ms; Silero hears it down to about this level.
    """
    return int(np.flatnonzero(np.abs(audio) > level)[-1]) + 1


def capture() -> EndOfSpeech:
    settings = AudioSettings(mode="voice", pre_roll_s=0.0)
    made = make_capture(settings, SileroVoiceActivityDetector.load(), clock=lambda: 0.0)
    assert isinstance(made, EndOfSpeech)
    return made


def listen(audio: np.ndarray) -> list[Recording]:
    """Tap, then feed `audio` in 10 ms blocks, as the microphone would."""
    end = capture()
    end.key_down()
    done = []
    for start in range(0, len(audio), BLOCK):
        if (recording := end.audio(audio[start : start + BLOCK])) is not None:
            done.append(recording)
    return done


async def test_each_question_ends_500_ms_after_the_voice(synthesizer: KokoroSynthesizer) -> None:
    delays = []
    for text in QUESTIONS:
        speech = await say(synthesizer, text)
        lead = np.zeros(RATE // 2, np.float32)
        (recording,) = listen(np.concatenate([lead, speech, np.zeros(2 * RATE, np.float32)]))
        delay = recording.audio.duration_s - (len(lead) + voice_end(speech)) / RATE
        delays.append(delay)
        louder = recording.audio.duration_s - (len(lead) + voice_end(speech, 0.01)) / RATE
        print(f"{delay * 1000:4.0f} ms ({louder * 1000:.0f} ms after -40 dB)  {text}")
    assert all(0.45 <= delay <= 0.55 for delay in delays), delays


@pytest.mark.parametrize(("pause_s", "parts"), [(0.3, 1), (0.45, 1), (0.8, 2)])
async def test_only_a_pause_of_half_a_second_ends_the_question(
    synthesizer: KokoroSynthesizer, pause_s: float, parts: int
) -> None:
    first = await say(synthesizer, "Mets un minuteur")
    second = await say(synthesizer, "de dix minutes pour les pâtes.")
    first = first[: voice_end(first)]  # the pause is exactly pause_s of silence
    gap = np.zeros(round(pause_s * RATE), np.float32)
    audio = np.concatenate([first, gap, second, np.zeros(2 * RATE, np.float32)])

    recordings = listen(audio)

    assert len(recordings) == 1  # listening closes after the first utterance
    ended = recordings[0].audio.duration_s
    if parts == 1:
        assert ended > (len(first) + len(gap)) / RATE + 0.5  # the whole question
    else:
        assert ended == pytest.approx(len(first) / RATE + 0.5, abs=0.05)


# --- Barge-in (M1-08) ---------------------------------------------------------------------------


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio))))


async def test_a_person_over_jarvis_interrupts_it_and_jarvis_alone_does_not(
    synthesizer: KokoroSynthesizer,
) -> None:
    """Jarvis's voice as speakers bring it back (quieter), and a person speaking over it.

    Both voices are Kokoro's French voice: Silero hears speech in both, only the level differs.
    """
    answer = await say(
        synthesizer,
        "Demain il fera beau à Bruxelles, avec un peu de vent l'après-midi, et vingt degrés.",
    )
    question = await say(synthesizer, "Non, attends, et pour samedi ?")
    echo = answer * np.float32(0.03 / rms(answer))  # Jarvis at the microphone
    speech = question * np.float32(0.15 / rms(question))
    start = RATE  # the person speaks one second into the answer
    mixed = echo.copy()
    mixed[start : start + len(speech)] += speech[: len(mixed) - start]

    def barge_in(audio: np.ndarray) -> float:
        """Seconds into `audio` when Jarvis is interrupted, inf if never."""
        heard: list[str] = []

        class Live:
            def started(self) -> None:
                heard.append("started")

            def recorded(self, samples: np.ndarray) -> None: ...

            def ended(self) -> None: ...

            def abandoned(self) -> None: ...

        settings = AudioSettings(mode="voice", pre_roll_s=0.2)
        detector = SileroVoiceActivityDetector.load()
        end = make_capture(settings, detector, clock=lambda: 0.0, live=Live())
        assert isinstance(end, EndOfSpeech)
        end.speaking(True)
        for index in range(0, len(audio), BLOCK):
            end.audio(audio[index : index + BLOCK])
            if heard:
                return (index + BLOCK) / RATE
        return float("inf")

    assert barge_in(echo) == float("inf")  # Jarvis alone, for the whole answer
    half = len(echo) // 2
    paused = np.concatenate([echo[:half], np.zeros(2 * RATE, np.float32), echo[half:]])
    assert barge_in(paused) == float("inf")  # a 2 s pause inside it (a tool call)
    first_word = int(np.flatnonzero(np.abs(speech) > 0.01)[0]) / RATE
    delay = barge_in(mixed) - start / RATE - first_word
    print(f"barge-in {delay * 1000:.0f} ms after the person's first word")
    assert delay < 0.5


def reverb(audio: np.ndarray, rng: np.random.Generator, rt60_s: float = 0.4) -> np.ndarray:
    """A room: a direct path, then a random tail decaying by 60 dB in `rt60_s`."""
    length = int(rt60_s * RATE)
    response = rng.standard_normal(length) * np.exp(-6.9 * np.arange(length) / length)
    response[0] = 8.0
    response /= np.sqrt(np.sum(response**2))
    return np.convolve(audio, response)[: len(audio)].astype(np.float32)


async def test_a_timer_ring_does_not_interrupt_itself(synthesizer: KokoroSynthesizer) -> None:
    """The chime and the words are two playbacks, so Jarvis's level is learnt from its words.

    Watched as one playback, the chime (not speech to Silero) set the level, and the louder
    words interrupted the ring in about 8 of 60 such rooms (review of M1-08).
    """
    from jarvis.satellite.chime import chime

    bell = resample(chime(), RATE).samples
    words = await say(synthesizer, "Le minuteur pâtes est terminé.")
    gap = np.zeros(int(0.08 * RATE), np.float32)
    ring = np.concatenate([gap, bell, gap, words])
    words_start = 2 * len(gap) + len(bell)
    heard: list[str] = []

    class Live:
        def started(self) -> None:
            heard.append("started")

        def recorded(self, samples: np.ndarray) -> None: ...

        def ended(self) -> None: ...

        def abandoned(self) -> None: ...

    detector = SileroVoiceActivityDetector.load()
    for seed in range(20):
        for level in (0.01, 0.03, 0.1):
            rng = np.random.default_rng(seed)
            mic = reverb(ring * np.float32(level / rms(ring)), rng)
            mic += rng.standard_normal(len(mic)).astype(np.float32) * np.float32(0.0015)
            settings = AudioSettings(mode="voice", pre_roll_s=0.2)
            end = make_capture(settings, detector, clock=lambda: 0.0, live=Live())
            assert isinstance(end, EndOfSpeech)
            for part in (mic[:words_start], mic[words_start:]):
                end.speaking(True)
                for index in range(0, len(part), BLOCK):
                    end.audio(part[index : index + BLOCK])
                end.speaking(False)
            assert heard == [], (seed, level)
