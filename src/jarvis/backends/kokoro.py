"""Speech synthesis with Kokoro-82M (ONNX), phonemes from espeak-ng (ticket P-04, ADR 0011).

Kokoro reads phonemes, not text. espeak-ng (GPL-3.0) turns French text into phonemes;
it runs as a separate, unmodified program called on the command line, never loaded
into this process (ADR 0011). The model and the voices come from Hugging Face
(`onnx-community/Kokoro-82M-v1.0-ONNX`, Apache-2.0), downloaded once to the cache.

The model runs with onnxruntime on the CPU: about 82 million parameters, light enough
for every machine (technical spec, section 4), and it leaves the GPU to Whisper and
the LLM. Text is personal data: it is synthesized, never logged.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from jarvis.backends import BackendMissingError
from jarvis.shared.config import TTSSettings
from jarvis.shared.engines import AudioChunk, EngineUnavailableError, UnsupportedLanguageError

log = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
MAX_TOKENS = 510  # the model's context, without the two padding tokens
STYLE_DIM = 256
INSTALL_HINT = "uv sync --extra voice"
ESPEAK_HINT = (
    "install eSpeak NG (winget install eSpeak-NG.eSpeak-NG on Windows, "
    "apt install espeak-ng on Linux) or set tts.espeak_path"
)
WINDOWS_ESPEAK = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "eSpeak NG"

# Voice name prefix -> language (Kokoro's convention: "ff_siwis" is French, female).
VOICE_LANGUAGES = {"a": "en", "b": "en", "f": "fr", "e": "es", "i": "it", "p": "pt", "h": "hi"}
DEFAULT_VOICES = {"fr": "ff_siwis", "en": "af_heart"}
WARM_UP_TEXT = {"fr": "Bonjour.", "en": "Hello."}  # synthesized at load, never played
ESPEAK_VOICES = {"fr": "fr-fr", "en": "en-us", "es": "es", "it": "it", "pt": "pt-br", "hi": "hi"}

# Multi-character espeak phonemes that Kokoro writes as one symbol (as misaki does).
_TIES = [
    ("a^ɪ", "I"), ("a^ʊ", "W"), ("d^z", "ʣ"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("o^ʊ", "O"),
    ("ə^ʊ", "Q"), ("s^s", "S"), ("t^s", "ʦ"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"),
]  # fmt: skip
# Punctuation Kokoro knows; espeak drops it, so it is put back between phonemized runs.
_PUNCTUATION = re.compile(r'\s*([;:,.!?—…"()“”«»]+)\s*')
_OPENERS = "“("  # punctuation that sticks to the next word
_QUOTES = str.maketrans({"«": "“", "»": "”"})  # Kokoro has no French quotes
# The model pads its speech with about 400 ms of silence on each side (P-04 listening:
# 800 ms gaps between sentences). It is trimmed to a pause that fits the punctuation.
TRIM_DB = 60  # below the loudest 10 ms: silence (the padding is about 1e-7)
LEAD_S = 0.02
# Added to the fading end of the last syllable (about 100 ms): conversational pauses.
PAUSES_S = {",": 0.08, ";": 0.08, ":": 0.08, "—": 0.08, ".": 0.18, "!": 0.18, "?": 0.18, "…": 0.18}
WORD_PAUSE_S = 0.04  # a batch that ends inside a sentence
_LANGUAGE_FLAG = re.compile(r"\([a-z-]+\)")  # espeak marks a language switch: "(en)"


class Phonemizer(Protocol):
    def __call__(self, text: str, lang: str) -> str:
        """Phonemes of `text` (IPA, with Kokoro's punctuation kept). Worker threads only."""
        ...


class Session(Protocol):
    """The part of `onnxruntime.InferenceSession` used here."""

    def run(self, output_names: Any, input_feed: Mapping[str, Any]) -> list[Any]: ...


def find_espeak(configured: str | None = None) -> str:
    """Path of the espeak-ng program. Raises `EngineUnavailableError` if it is missing."""
    candidates = [configured] if configured else ["espeak-ng", str(WINDOWS_ESPEAK / "espeak-ng")]
    for candidate in candidates:
        if found := shutil.which(candidate):
            return found
    where = f"tts.espeak_path {configured!r} does not exist" if configured else "not found"
    raise EngineUnavailableError(f"espeak-ng {where}: {ESPEAK_HINT}")


class EspeakPhonemizer:
    """Runs the espeak-ng program once per text (ADR 0011: a separate, unmodified program)."""

    def __init__(self, executable: str, *, run: Callable[..., Any] = subprocess.run) -> None:
        self.executable = executable
        self._run = run

    def __call__(self, text: str, lang: str) -> str:
        voice = ESPEAK_VOICES.get(lang)
        if voice is None:
            raise UnsupportedLanguageError(f"espeak-ng has no voice configured for {lang!r}")
        # Runs of words between punctuation marks, one per line: espeak answers each line
        # with one line of phonemes, and the punctuation goes back in between.
        parts = _PUNCTUATION.split(text)
        runs = [part.strip() for part in parts[0::2]]
        spoken = [run for run in runs if run]
        phonemized = iter(self._phonemize(spoken, voice) if spoken else [])
        out: list[str] = []
        for index, part in enumerate(parts):
            if index % 2:
                out.append(part.translate(_QUOTES))
            elif part.strip():
                out.append(next(phonemized))
        return _join(out)

    def _phonemize(self, runs: list[str], voice: str) -> list[str]:
        try:
            result = self._run(
                [self.executable, "-q", "-b", "1", "--ipa", "--tie=^", "-v", voice],
                input="\n".join(runs).encode("utf-8"),
                capture_output=True,
                check=True,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise EngineUnavailableError(f"espeak-ng failed: {exc}") from exc
        lines = [line.strip() for line in result.stdout.decode("utf-8").splitlines()]
        lines = [line for line in lines if line]
        if len(lines) != len(runs):
            # Not expected; fall back to one call per run to keep words and punctuation aligned.
            if len(runs) == 1:
                return [" ".join(lines)]
            return [self._phonemize([run], voice)[0] for run in runs]
        return [_clean(line) for line in lines]


def _clean(phonemes: str) -> str:
    phonemes = _LANGUAGE_FLAG.sub("", phonemes)
    for tied, symbol in _TIES:
        phonemes = phonemes.replace(tied, symbol)
    # "-" joins an unstressed word to the next ("dy- pˈɛ̃"); Kokoro has no such symbol.
    return phonemes.replace("^", "").replace("_", " ").replace("-", "")


def _join(parts: list[str]) -> str:
    """Phoneme runs and punctuation, spaced as Kokoro expects: "bɔ̃ʒˈuʁ, sa vˈa?"."""
    text = ""
    for part in parts:
        if _PUNCTUATION.fullmatch(part):
            if part[0] not in _OPENERS:
                text = text.rstrip()
            text += part + ("" if part[-1] in _OPENERS else " ")
        else:
            text += part + " "
    return re.sub(r"\s+", " ", text).strip()


class KokoroSynthesizer:
    """`Synthesizer` backed by a loaded Kokoro model. Create it with `load`."""

    def __init__(
        self,
        session: Session,
        *,
        vocab: Mapping[str, int],
        voices: Callable[[str], npt.NDArray[np.float32]],
        phonemizer: Phonemizer,
        settings: TTSSettings,
    ) -> None:
        self._session = session
        self._vocab = dict(vocab)
        self._symbols = {index: symbol for symbol, index in self._vocab.items()}
        self._load_voice = voices
        self._voices: dict[str, npt.NDArray[np.float32]] = {}
        self._phonemize = phonemizer
        self._settings = settings
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls,
        settings: TTSSettings,
        *,
        phonemizer: Phonemizer | None = None,
        download: Callable[[str], str] | None = None,
        open_session: Callable[[str], Session] | None = None,
    ) -> KokoroSynthesizer:
        """Download (once), load and warm up the model. Raises `EngineUnavailableError`."""
        started = time.perf_counter()
        phonemizer = phonemizer or EspeakPhonemizer(find_espeak(settings.espeak_path))
        fetch = download or _hugging_face(settings)
        try:
            model_path = fetch(settings.model_file)
            vocab = _vocab(fetch("tokenizer.json"))
        except BackendMissingError:
            raise
        except Exception as exc:
            raise EngineUnavailableError(f"cannot get Kokoro {settings.model!r}: {exc}") from exc

        def voice(name: str) -> npt.NDArray[np.float32]:
            path = fetch(f"voices/{name}.bin")
            return np.fromfile(path, dtype=np.float32).reshape(-1, STYLE_DIM)

        try:
            if open_session is None:
                session = _onnx_session(model_path, threads=settings.cpu_threads)
            else:
                session = open_session(model_path)
        except BackendMissingError:
            raise
        except Exception as exc:
            raise EngineUnavailableError(f"cannot load Kokoro on the CPU: {exc}") from exc
        synthesizer = cls(
            session, vocab=vocab, voices=voice, phonemizer=phonemizer, settings=settings
        )
        synthesizer._warm_up()
        log.info(
            "Kokoro %s ready on the CPU in %.1f s",
            settings.model_file,
            time.perf_counter() - started,
            extra={"model": settings.model, "model_file": settings.model_file},
        )
        return synthesizer

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        name = self._voice_name(lang, voice)
        if not text.strip():
            return
        style_table = await asyncio.to_thread(self._voice, name)
        phonemes = await asyncio.to_thread(self._phonemize, text, lang)
        for tokens in self._batches(phonemes):
            started = time.perf_counter()
            samples = await asyncio.to_thread(self._infer, tokens, style_table)
            samples = _trim(samples, pause_s=self._pause_after(tokens))
            elapsed_ms = (time.perf_counter() - started) * 1000
            duration_s = len(samples) / SAMPLE_RATE
            log.info(
                "synthesized %.1f s of speech in %.0f ms (%d phonemes, %s)",
                duration_s,
                elapsed_ms,
                len(tokens),
                name,
                extra={
                    "audio_s": round(duration_s, 3),
                    "tts_ms": round(elapsed_ms, 1),
                    "phonemes": len(tokens),
                    "voice": name,
                    "lang": lang,
                },
            )
            yield AudioChunk(samples, SAMPLE_RATE)

    def style_table(self, voice: str) -> npt.NDArray[np.float32]:
        """A voice's style vectors, shape (n, 256), whatever its language (training data)."""
        if not re.fullmatch(r"[a-z]{2}_[a-z0-9]+", voice):
            raise ValueError(f"unknown Kokoro voice {voice!r}")
        return self._voice(voice)

    def phonemes(self, text: str, lang: str) -> str:
        """The phonemes Kokoro would read for `text`. Blocking (runs espeak-ng)."""
        return self._phonemize(text, lang)

    def render(
        self, phonemes: str, style_table: npt.NDArray[np.float32], *, speed: float = 1.0
    ) -> npt.NDArray[np.float32]:
        """Speech for `phonemes` at 24 kHz, without the model's silent padding. Blocking.

        For training data (wake word, ticket M1-07): any phonemes, any style table (a
        voice's, or a blend of two), any speed. Not used to answer the family.
        """
        tokens = [self._vocab[symbol] for symbol in phonemes if symbol in self._vocab]
        if not tokens:
            return np.zeros(0, np.float32)
        samples = np.asarray(self._infer(tokens[:MAX_TOKENS], style_table, speed), np.float32)
        return _trim(samples, pause_s=0.0)

    def _voice_name(self, lang: str, voice: str | None) -> str:
        if voice is None:
            configured = self._settings.voice
            if configured and VOICE_LANGUAGES.get(configured[:1]) == lang:
                voice = configured
            elif lang in DEFAULT_VOICES:
                voice = DEFAULT_VOICES[lang]
            else:
                raise UnsupportedLanguageError(f"Kokoro has no voice configured for {lang!r}")
        if not re.fullmatch(r"[a-z]{2}_[a-z0-9]+", voice):
            raise ValueError(f"unknown Kokoro voice {voice!r}")
        if VOICE_LANGUAGES.get(voice[:1]) != lang:
            raise ValueError(f"Kokoro voice {voice!r} does not speak {lang!r}")
        return voice

    def _voice(self, name: str) -> npt.NDArray[np.float32]:
        if name not in self._voices:
            try:
                self._voices[name] = self._load_voice(name)
            except Exception as exc:
                raise ValueError(f"unknown Kokoro voice {name!r}: {exc}") from exc
        return self._voices[name]

    def _batches(self, phonemes: str) -> list[list[int]]:
        """Token ids, in batches the model accepts, cut after a space or punctuation."""
        tokens = [self._vocab[symbol] for symbol in phonemes if symbol in self._vocab]
        breaks = {self._vocab[s] for s in " ,.;:!?" if s in self._vocab}
        batches = []
        while len(tokens) > MAX_TOKENS:
            cut = max((i + 1 for i in range(MAX_TOKENS) if tokens[i] in breaks), default=0)
            cut = cut or MAX_TOKENS
            batches.append(tokens[:cut])
            tokens = tokens[cut:]
        return [*batches, tokens] if tokens else batches

    def _pause_after(self, tokens: list[int]) -> float:
        ending = "".join(self._symbols.get(t, "") for t in tokens[-3:]).rstrip(' "”)')
        return PAUSES_S.get(ending[-1:], WORD_PAUSE_S)

    def _infer(
        self,
        tokens: list[int],
        style_table: npt.NDArray[np.float32],
        speed: float | None = None,
    ) -> Any:
        style = style_table[min(len(tokens), len(style_table) - 1)][np.newaxis, :]
        feed = {
            "input_ids": np.array([[0, *tokens, 0]], dtype=np.int64),
            "style": style.astype(np.float32),
            "speed": np.array([self._settings.speed if speed is None else speed], dtype=np.float32),
        }
        with self._lock:
            try:
                (waveform,) = self._session.run(None, feed)
            except Exception as exc:
                raise EngineUnavailableError(f"Kokoro failed: {exc}") from exc
        return np.asarray(waveform, dtype=np.float32).reshape(-1)

    def _warm_up(self) -> None:
        # The first run allocates onnxruntime's buffers and checks the voice file; the
        # phonemization starts espeak-ng once, so that its first start (slow when the
        # antivirus scans it) does not fall on the first answer.
        name = self._settings.voice or DEFAULT_VOICES["fr"]
        lang = VOICE_LANGUAGES.get(name[:1], "fr")
        phonemes = self._phonemize(WARM_UP_TEXT.get(lang, "Hello."), lang)
        tokens = [self._vocab[s] for s in phonemes if s in self._vocab]
        self._infer(tokens, self._voice(name))


def _trim(samples: npt.NDArray[np.float32], *, pause_s: float) -> npt.NDArray[np.float32]:
    """The speech without the model's silent padding, followed by `pause_s` of silence."""
    frame = SAMPLE_RATE // 100
    frames = len(samples) // frame
    if frames == 0:
        return samples
    rms = np.sqrt(np.mean(np.square(samples[: frames * frame].reshape(frames, frame)), axis=1))
    loud = np.flatnonzero(rms > rms.max() * 10 ** (-TRIM_DB / 20))
    if not loud.size:
        return samples
    start = max(0, loud[0] * frame - int(LEAD_S * SAMPLE_RATE))
    end = min(len(samples), (loud[-1] + 1) * frame)
    pause = np.zeros(int(pause_s * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([samples[start:end], pause]).astype(np.float32)


def _hugging_face(settings: TTSSettings) -> Callable[[str], str]:
    def fetch(filename: str) -> str:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise BackendMissingError(
                f"huggingface_hub is not installed: run `{INSTALL_HINT}`"
            ) from exc
        # The cache first: no request to the Hub at each start once the files are there.
        try:
            path = hf_hub_download(
                settings.model, filename, cache_dir=settings.model_dir, local_files_only=True
            )
        except Exception:  # LocalEntryNotFoundError: not downloaded yet
            path = hf_hub_download(settings.model, filename, cache_dir=settings.model_dir)
        return str(path)

    return fetch


def _vocab(tokenizer_path: str) -> dict[str, int]:
    import json

    with open(tokenizer_path, encoding="utf-8") as file:
        vocab: dict[str, int] = json.load(file)["model"]["vocab"]
    return vocab


def _onnx_session(path: str, *, threads: int) -> Session:
    try:
        import onnxruntime
    except ImportError as exc:
        raise BackendMissingError(f"onnxruntime is not installed: run `{INSTALL_HINT}`") from exc
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3  # errors only
    options.intra_op_num_threads = min(threads, os.cpu_count() or threads)
    session: Session = onnxruntime.InferenceSession(
        path, sess_options=options, providers=["CPUExecutionProvider"]
    )
    return session


if TYPE_CHECKING:
    from jarvis.shared.engines import Synthesizer

    def _check(synthesizer: KokoroSynthesizer) -> Synthesizer:
        return synthesizer
