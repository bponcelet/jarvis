"""Kokoro synthesizer (ticket P-04, ADR 0011), against stand-ins for espeak-ng and onnxruntime.

No model, espeak-ng or onnxruntime needed: the real ones are exercised by
`test_kokoro_model.py` (marker `model`, run by hand).
"""

from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from jarvis.backends import kokoro
from jarvis.backends.kokoro import EspeakPhonemizer, KokoroSynthesizer
from jarvis.shared.config import TTSSettings
from jarvis.shared.engines import (
    AudioChunk,
    EngineUnavailableError,
    Synthesizer,
    UnsupportedLanguageError,
)

VOCAB = {symbol: index for index, symbol in enumerate("$;:,.!?— abdefijklmnoprstuvwyzɑɔəɛʁʒˈ̃ʃ", 0)}


class FakeSession:
    """Returns 100 samples per token; records each run."""

    def __init__(self, *, fail: bool = False) -> None:
        self.runs: list[Mapping[str, Any]] = []
        self.fail = fail

    def run(self, output_names: Any, input_feed: Mapping[str, Any]) -> list[Any]:
        if self.fail:
            raise RuntimeError("bad input")
        self.runs.append(input_feed)
        tokens = input_feed["input_ids"].shape[1]
        return [np.full((1, tokens * 100), 0.1, np.float32)]


def style_table(name: str) -> npt.NDArray[np.float32]:
    if name not in {"ff_siwis", "af_heart", "ff_other"}:
        raise FileNotFoundError(name)
    rows = np.arange(kokoro.MAX_TOKENS + 1, dtype=np.float32)[:, np.newaxis]
    return np.repeat(rows, kokoro.STYLE_DIM, axis=1)  # row n holds n: shows which row is used


def echo_phonemizer(text: str, lang: str) -> str:
    return text.lower()  # stand-in: the text's letters are in VOCAB


def synthesizer(
    *, session: FakeSession | None = None, phonemizer: Any = echo_phonemizer, **settings: Any
) -> KokoroSynthesizer:
    return KokoroSynthesizer(
        session or FakeSession(),
        vocab=VOCAB,
        voices=style_table,
        phonemizer=phonemizer,
        settings=TTSSettings(**settings),
    )


async def collect(synth: Synthesizer, text: str, lang: str = "fr", **kw: Any) -> list[AudioChunk]:
    return [chunk async for chunk in synth.synthesize(text, lang, **kw)]


# --- Synthesis --------------------------------------------------------------------------


def test_is_a_synthesizer() -> None:
    assert isinstance(synthesizer(), Synthesizer)


async def test_a_sentence_becomes_24_khz_audio() -> None:
    session = FakeSession()
    chunks = await collect(synthesizer(session=session, speed=1.2), "Bonjour, ça va")

    assert [c.sample_rate for c in chunks] == [24_000]
    assert chunks[0].samples.dtype == np.float32
    (feed,) = session.runs
    ids = feed["input_ids"][0].tolist()
    assert ids[0] == ids[-1] == 0  # padding token at both ends
    assert ids[1:-1] == [VOCAB[s] for s in "bonjour, a va"]  # "ç" is not in the vocabulary
    assert feed["style"].shape == (1, 256)
    assert feed["style"][0, 0] == len(ids) - 2  # the style row matches the token count
    assert feed["speed"].tolist() == pytest.approx([1.2])


def test_render_reads_any_phonemes_with_any_style_and_speed() -> None:
    """Training data for the wake word (M1-07): an English voice, French phonemes."""
    session = FakeSession()
    synth = synthesizer(session=session)
    blend = (synth.style_table("af_heart") + synth.style_table("ff_siwis")) / 2

    samples = synth.render("ʒaʁvˈis", blend, speed=0.8)

    (feed,) = session.runs
    assert feed["input_ids"][0, 1:-1].tolist() == [VOCAB[s] for s in "ʒaʁvˈis"]
    assert feed["speed"].tolist() == pytest.approx([0.8])
    assert feed["style"][0, 0] == 7  # the blend's row for 7 tokens
    assert samples.dtype == np.float32 and len(samples) > 0
    assert len(synth.render("§", blend)) == 0  # no known phoneme: no run
    assert len(session.runs) == 1


@pytest.mark.parametrize("text", ["", "   ", "\n"])
async def test_blank_text_gives_no_audio(text: str) -> None:
    session = FakeSession()
    assert await collect(synthesizer(session=session), text) == []
    assert session.runs == []


async def test_long_text_is_split_into_batches_at_spaces() -> None:
    session = FakeSession()
    text = " ".join(["bonjour"] * 120)  # 959 symbols
    chunks = await collect(synthesizer(session=session), text)

    assert len(chunks) == len(session.runs) == 2
    for feed in session.runs:
        ids = feed["input_ids"][0].tolist()
        assert len(ids) - 2 <= kokoro.MAX_TOKENS
        assert ids[-2] in {VOCAB[" "], VOCAB["r"]}  # cut after a space, or at the very end


async def test_closing_the_stream_stops_synthesis() -> None:
    session = FakeSession()
    stream = synthesizer(session=session).synthesize(" ".join(["bonjour"] * 300), "fr")
    await anext(stream)
    await stream.aclose()
    assert len(session.runs) == 1


# --- Voices and languages ---------------------------------------------------------------


async def test_configured_voice_is_used_for_its_language() -> None:
    synth = synthesizer(voice="ff_other")
    assert synth._voice_name("fr", None) == "ff_other"
    assert synth._voice_name("en", None) == "af_heart"  # another language: its default voice


async def test_default_french_voice() -> None:
    assert synthesizer()._voice_name("fr", None) == "ff_siwis"


async def test_language_without_a_voice() -> None:
    with pytest.raises(UnsupportedLanguageError):
        await collect(synthesizer(), "Hallo", "nl")


@pytest.mark.parametrize("voice", ["nobody", "../secret", "ff_missing"])
async def test_unknown_voice(voice: str) -> None:
    with pytest.raises(ValueError, match="voice"):
        await collect(synthesizer(), "Bonjour", voice=voice)


async def test_voice_of_another_language() -> None:
    with pytest.raises(ValueError, match="does not speak"):
        await collect(synthesizer(), "Bonjour", voice="af_heart")


async def test_model_failure() -> None:
    with pytest.raises(EngineUnavailableError, match="Kokoro"):
        await collect(synthesizer(session=FakeSession(fail=True)), "Bonjour")


async def test_log_gives_timing_never_the_text(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="jarvis.backends.kokoro"):
        await collect(synthesizer(), "Rendez-vous chez le docteur")

    (record,) = caplog.records
    assert record.__dict__["tts_ms"] >= 0 and record.__dict__["voice"] == "ff_siwis"
    assert "docteur" not in record.getMessage() + str(record.__dict__)


# --- Loading ----------------------------------------------------------------------------


def test_load_downloads_model_vocab_and_voice(tmp_path: Any) -> None:
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"model": {"vocab": {"$": 0, "b": 1, "ɔ": 2}}}', encoding="utf-8")
    voice = tmp_path / "ff_siwis.bin"
    style_table("ff_siwis").tofile(voice)
    files = {"onnx/model_quantized.onnx": "model", "tokenizer.json": str(tokenizer)}
    files["voices/ff_siwis.bin"] = str(voice)
    fetched: list[str] = []
    session = FakeSession()

    def download(name: str) -> str:
        fetched.append(name)
        return files[name]

    synth = KokoroSynthesizer.load(
        TTSSettings(),
        phonemizer=echo_phonemizer,
        download=download,
        open_session=lambda path: session,
    )

    assert isinstance(synth, KokoroSynthesizer)
    assert fetched == ["onnx/model_quantized.onnx", "tokenizer.json", "voices/ff_siwis.bin"]
    assert len(session.runs) == 1  # warmed up


def test_load_warms_up_espeak_too(tmp_path: Any) -> None:
    # espeak-ng's first start must not fall on the first answer of the session.
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"model": {"vocab": {"$": 0, "b": 1, "o": 2}}}', encoding="utf-8")
    voice = tmp_path / "ff_siwis.bin"
    style_table("ff_siwis").tofile(voice)
    files = {"tokenizer.json": str(tokenizer), "voices/ff_siwis.bin": str(voice)}
    phonemized: list[tuple[str, str]] = []

    def phonemizer(text: str, lang: str) -> str:
        phonemized.append((text, lang))
        return text.lower()

    KokoroSynthesizer.load(
        TTSSettings(),
        phonemizer=phonemizer,
        download=lambda name: files.get(name, "model"),
        open_session=lambda path: FakeSession(),
    )
    assert phonemized == [("Bonjour.", "fr")]


class FakeHub:
    """Stands in for `huggingface_hub`: a cache that holds `cached`, a network that works."""

    def __init__(self, cached: set[str]) -> None:
        self.cached = cached
        self.calls: list[tuple[str, bool]] = []

    def hf_hub_download(
        self, repo_id: str, filename: str, *, cache_dir: Any = None, local_files_only: bool = False
    ) -> str:
        self.calls.append((filename, local_files_only))
        if local_files_only and filename not in self.cached:
            raise FileNotFoundError(filename)  # the library raises LocalEntryNotFoundError
        return f"/cache/{filename}"


def test_model_files_come_from_the_cache_without_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = FakeHub(cached={"tokenizer.json"})
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    fetch = kokoro._hugging_face(TTSSettings())

    assert fetch("tokenizer.json") == "/cache/tokenizer.json"
    assert hub.calls == [("tokenizer.json", True)]  # no request to the Hub
    assert fetch("voices/ff_siwis.bin") == "/cache/voices/ff_siwis.bin"
    assert hub.calls[1:] == [("voices/ff_siwis.bin", True), ("voices/ff_siwis.bin", False)]


def test_load_without_espeak_explains_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kokoro.shutil, "which", lambda name: None)
    with pytest.raises(EngineUnavailableError, match=r"winget install eSpeak-NG"):
        KokoroSynthesizer.load(TTSSettings())


def test_configured_espeak_path_must_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kokoro.shutil, "which", lambda name: None)
    with pytest.raises(EngineUnavailableError, match=r"tts\.espeak_path"):
        kokoro.find_espeak("D:/tools/espeak-ng.exe")


def test_load_failure_of_the_model(tmp_path: Any) -> None:
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"model": {"vocab": {"$": 0}}}', encoding="utf-8")

    def broken(path: str) -> Any:
        raise RuntimeError("protobuf parsing failed")

    with pytest.raises(EngineUnavailableError, match="cannot load Kokoro"):
        KokoroSynthesizer.load(
            TTSSettings(),
            phonemizer=echo_phonemizer,
            download=lambda name: str(tokenizer),
            open_session=broken,
        )


def test_download_failure() -> None:
    def offline(name: str) -> str:
        raise OSError("no network")

    with pytest.raises(EngineUnavailableError, match="cannot get Kokoro"):
        KokoroSynthesizer.load(TTSSettings(), phonemizer=echo_phonemizer, download=offline)


# --- espeak-ng ----------------------------------------------------------------------------


class FakeEspeak:
    """Answers each input line with one line of "phonemes", like the espeak-ng program."""

    def __init__(self, answer: Any = None, *, fail: Exception | None = None) -> None:
        self.calls: list[tuple[Sequence[str], bytes]] = []
        self.answer = answer or (lambda line: f"[{line}]")
        self.fail = fail

    def __call__(self, args: Sequence[str], *, input: bytes, **kwargs: Any) -> Any:
        if self.fail:
            raise self.fail
        self.calls.append((args, input))
        lines = input.decode("utf-8").split("\n")
        out = "\n".join(f" {self.answer(line)}" for line in lines) + "\n"
        return subprocess.CompletedProcess(args, 0, stdout=out.encode("utf-8"), stderr=b"")


def test_espeak_runs_as_a_separate_program_with_the_french_voice() -> None:
    espeak = FakeEspeak()
    EspeakPhonemizer("espeak-ng", run=espeak)("Bonjour", "fr")

    ((args, stdin),) = espeak.calls
    assert args[0] == "espeak-ng"
    assert "--ipa" in args and args[args.index("-v") + 1] == "fr-fr"
    assert stdin == b"Bonjour"  # UTF-8 on stdin, not on the command line


def test_punctuation_is_kept_between_phonemized_runs() -> None:
    espeak = FakeEspeak()
    phonemes = EspeakPhonemizer("espeak-ng", run=espeak)("Bonjour, ça va ? Très bien.", "fr")

    assert phonemes == "[Bonjour], [ça va]? [Très bien]."
    ((_, stdin),) = espeak.calls  # one program run for the whole sentence
    assert stdin.decode() == "Bonjour\nça va\nTrès bien"


def test_french_quotes_become_the_quotes_kokoro_knows() -> None:
    espeak = FakeEspeak()
    phonemes = EspeakPhonemizer("espeak-ng", run=espeak)(
        "J'ai ajouté « du pain » à la liste.", "fr"
    )

    # Kokoro has no « »; an opening quote sticks to the next word, a closing one to the last.
    assert phonemes == "[J'ai ajouté] “[du pain]” [à la liste]."


def test_ties_and_language_flags_are_converted() -> None:
    espeak = FakeEspeak(lambda line: "(en)t^ʃˈat(fr) d^ʒˈo")
    assert EspeakPhonemizer("espeak-ng", run=espeak)("chat", "fr") == "ʧˈat ʤˈo"


def test_espeak_word_joins_are_dropped() -> None:
    # Real espeak-ng 1.52 output for "du pain": "-" joins an unstressed word to the next.
    espeak = FakeEspeak(lambda line: "dy- pˈɛ̃")
    assert EspeakPhonemizer("espeak-ng", run=espeak)("du pain", "fr") == "dy pˈɛ̃"


def test_espeak_failure() -> None:
    espeak = FakeEspeak(fail=FileNotFoundError("espeak-ng"))
    with pytest.raises(EngineUnavailableError, match="espeak-ng"):
        EspeakPhonemizer("espeak-ng", run=espeak)("Bonjour", "fr")


def test_espeak_has_no_voice_for_the_language() -> None:
    with pytest.raises(UnsupportedLanguageError):
        EspeakPhonemizer("espeak-ng", run=FakeEspeak())("Hallo", "nl")


def test_the_cpu_session_uses_the_configured_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    # On hybrid processors onnxruntime's default (every core) is slower than 8 threads.
    created: list[tuple[str, Any, list[str]]] = []

    class Options:
        intra_op_num_threads = 0
        log_severity_level = 2

    class FakeOnnxRuntime:
        SessionOptions = Options

        @staticmethod
        def InferenceSession(path: str, sess_options: Any, providers: list[str]) -> Any:
            created.append((path, sess_options, providers))
            return FakeSession()

    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", FakeOnnxRuntime)
    monkeypatch.setattr(kokoro.os, "cpu_count", lambda: 16)
    kokoro._onnx_session("model.onnx", threads=6)

    ((path, options, providers),) = created
    assert path == "model.onnx" and providers == ["CPUExecutionProvider"]
    assert options.intra_op_num_threads == 6


def test_cpu_threads_default_and_bounds() -> None:
    assert TTSSettings().cpu_threads == 8
    with pytest.raises(ValueError):
        TTSSettings(cpu_threads=0)


class PaddedSession(FakeSession):
    """Speech between 400 ms of near silence on both sides, as the real model returns."""

    def run(self, output_names: Any, input_feed: Mapping[str, Any]) -> list[Any]:
        (speech,) = super().run(output_names, input_feed)
        quiet = np.full((1, 9_600), 1e-7, np.float32)
        return [np.concatenate([quiet, speech + 0.2, quiet], axis=1)]


def silence_ms(samples: npt.NDArray[np.float32]) -> tuple[float, float]:
    loud = np.flatnonzero(np.abs(samples) > 0.01)
    return loud[0] / 24, (len(samples) - 1 - loud[-1]) / 24


@pytest.mark.parametrize(
    ("text", "pause_ms"),
    [("bonjour,", 80), ("bonjour.", 180), ("bonjour !", 180), ("bonjour", 40)],
)
async def test_the_model_silences_are_trimmed_to_a_pause_that_fits_the_punctuation(
    text: str, pause_ms: float
) -> None:
    # P-04 listening: 400 ms of silence on each side made 800 ms gaps between sentences.
    (chunk,) = await collect(synthesizer(session=PaddedSession()), text)
    lead, trail = silence_ms(chunk.samples)
    assert lead <= 25
    assert trail == pytest.approx(pause_ms, abs=12)


async def test_trimming_keeps_all_of_the_speech() -> None:
    (chunk,) = await collect(synthesizer(session=PaddedSession()), "bonjour")
    assert np.count_nonzero(chunk.samples > 0.25) == 9 * 100  # 7 symbols + 2 padding tokens
