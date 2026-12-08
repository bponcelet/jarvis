"""Every prerequisite of Jarvis, tested for real: `uv run jarvis check` (ticket P-09).

Each check prints one line, `OK`, `WARN` or `FAIL`, and what to do when it is not OK. The
engines are really loaded and run: the model answers, speech is synthesized and then
transcribed back, all in memory (no audio on disk). The first run downloads the models.

Optional services (SearXNG) and what Jarvis can do without (the household's location)
are warnings. The exit code is 1 if a check failed, else 0.

Messages printed here are for the operator (English), not for the family.
"""

from __future__ import annotations

import asyncio
import re
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TextIO

import httpx
import numpy as np

from jarvis.backends import factory, ollama
from jarvis.satellite import devices
from jarvis.services.memory.personality import load_core
from jarvis.services.memory.store import FactStore
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import AudioChunk, ChatMessage, LLMClient, Synthesizer, Transcriber
from jarvis.shared.i18n import t
from jarvis.shared.resample import resample

HTTP_TIMEOUT_S = 2.0
STT_RATE = 16_000
ROUND_TRIP_MIN_WORDS = 0.6  # share of the sentence's words heard back
INSTALL_VOICE = "uv sync --extra voice"
INSTALL_CUDA = "uv sync --extra voice --extra cuda"
GUIDE = "docs/getting-started-windows.md"


class Status(StrEnum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Result:
    name: str
    status: Status
    detail: str
    hint: str = ""


async def http_get_json(url: str) -> Any:
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_S) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.json()


def _find_espeak(configured: str | None) -> str:
    from jarvis.backends.kokoro import find_espeak

    return find_espeak(configured)


@dataclass
class Probes:
    """Everything the checks contact outside Python; the tests replace them."""

    get_json: Callable[[str], Awaitable[Any]] = http_get_json
    query_devices: Callable[[], devices.DeviceTable] = devices.query
    make_llm: Callable[[JarvisConfig], LLMClient] = factory.make_llm
    make_transcriber: Callable[[JarvisConfig], Transcriber] = factory.make_transcriber
    make_synthesizer: Callable[[JarvisConfig], Synthesizer] = factory.make_synthesizer
    find_espeak: Callable[[str | None], str] = _find_espeak


async def run_checks(
    config: JarvisConfig, probes: Probes | None = None, *, out: TextIO = sys.stdout
) -> int:
    """Run every check, printing each result as it comes. Returns the exit code."""
    results = []
    async for result in Checks(config, probes or Probes()).all():
        results.append(result)
        print(f"{result.status.value:<4} {result.name}: {result.detail}", file=out, flush=True)
        if result.hint:
            print(f"     -> {result.hint}", file=out, flush=True)
    failed = sum(result.status is Status.FAIL for result in results)
    warned = sum(result.status is Status.WARN for result in results)
    if not failed and not warned:
        print("Every prerequisite is OK.", file=out)
    else:
        print(f"{failed} failed, {warned} warnings (see {GUIDE}).", file=out)
    return 1 if failed else 0


@dataclass
class Checks:
    config: JarvisConfig
    probes: Probes
    _transcriber: Transcriber | None = field(default=None, init=False)
    _speech: AudioChunk | None = field(default=None, init=False)

    async def all(self) -> AsyncIterator[Result]:
        yield self.personality()
        yield self.memory()
        yield self.household()
        server = await self.llm_server()
        yield server
        if server.status is Status.OK:  # otherwise the next two would fail the same way
            yield await self.llm_answer()
            if (memory := await self.llm_memory()) is not None:
                yield memory
            if (context := await self.llm_context()) is not None:
                yield context
        for check in (self.speech_to_text, self.espeak, self.speech_synthesis, self.round_trip):
            if (result := await check()) is not None:
                yield result
        yield self.audio_devices()
        yield await self.searxng()

    # --- What Jarvis reads from disk ---------------------------------------------------

    def personality(self) -> Result:
        path = self.config.personality.core_path
        try:
            load_core(path)
        except ValueError as exc:
            hint = "run Jarvis from the repository root, or set personality.core_path"
            return Result("personality core", Status.FAIL, str(exc), hint)
        return Result("personality core", Status.OK, str(path))

    def memory(self) -> Result:
        path = self.config.memory.db_path
        try:
            store = FactStore(path)
        except Exception as exc:  # sqlite3 or OSError: reported as is
            return Result("remembered facts", Status.FAIL, f"cannot open {path}: {exc}")
        try:
            return Result("remembered facts", Status.OK, f"{len(store.all())} facts in {path}")
        finally:
            store.close()

    def household(self) -> Result:
        if self.config.household.latitude is None:
            hint = (
                "add JARVIS__HOUSEHOLD__LATITUDE and JARVIS__HOUSEHOLD__LONGITUDE to .env "
                f"({GUIDE}, section 8); until then the weather says it lacks the address"
            )
            return Result("household location", Status.WARN, "not set", hint)
        return Result("household location", Status.OK, "set (rounded to 2 decimals when sent)")

    # --- The language model -------------------------------------------------------------

    async def llm_server(self) -> Result:
        llm = self.config.llm
        if llm.backend == "fake":
            return Result("language model server", Status.OK, "fake model")
        base_url = str(llm.base_url).rstrip("/")
        try:
            listed = await self.probes.get_json(f"{base_url}/models")
            names = {entry["id"] for entry in listed["data"]}
        except Exception as exc:
            hint = "start Ollama (the Ollama app, or `ollama serve`), or fix llm.base_url"
            return Result("language model server", Status.FAIL, f"{base_url}: {exc}", hint)
        if llm.model not in names:
            detail = f"{llm.model} is not on {base_url}"
            hint = f"ollama pull {llm.model}"
            return Result("language model server", Status.FAIL, detail, hint)
        return Result("language model server", Status.OK, f"{llm.model} on {base_url}")

    async def llm_answer(self) -> Result:
        lang = self.config.languages[0]
        question = [ChatMessage(role="user", content=t("check.llm_question", lang))]
        started, first = time.perf_counter(), None
        answer = []
        try:
            llm = self.probes.make_llm(self.config)
            stream = llm.stream_chat(question, temperature=0.0, max_tokens=8)
            async for delta in stream:
                if delta.text:
                    first = first or time.perf_counter()
                    answer.append(delta.text)
        except Exception as exc:
            return Result("language model answer", Status.FAIL, str(exc))
        if first is None:
            return Result("language model answer", Status.FAIL, "the model answered nothing")
        detail = (
            f"{''.join(answer).strip()!r}, first token in {(first - started) * 1000:.0f} ms "
            "(the first question after a while also loads the model)"
        )
        return Result("language model answer", Status.OK, detail)

    async def llm_memory(self) -> Result | None:
        llm = self.config.llm
        if llm.backend == "fake" or self.config.hardware == "cpu":
            return None
        share = await ollama.gpu_share(str(llm.base_url), llm.model, self.probes.get_json)
        if share is None:
            return Result("model in GPU memory", Status.WARN, "unknown (not an Ollama server?)")
        if share < 1.0:
            detail = f"{share:.0%} in GPU memory, the rest on the CPU: answers are slower"
            hint = "close other programs using the GPU, or give Ollama a smaller context"
            return Result("model in GPU memory", Status.WARN, detail, hint)
        return Result("model in GPU memory", Status.OK, "all of it")

    async def llm_context(self) -> Result | None:
        """Ollama's OpenAI-compatible API ignores `llm.context_tokens`: compare (M1-04)."""
        llm = self.config.llm
        if llm.backend == "fake":
            return None
        loaded = await ollama.context_length(str(llm.base_url), llm.model, self.probes.get_json)
        if loaded is None:
            return None
        if loaded == llm.context_tokens:
            return Result("model context", Status.OK, f"{loaded} tokens")
        detail = f"Ollama loaded {loaded} tokens, llm.context_tokens is {llm.context_tokens}"
        hint = (
            "[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH', "
            f"'{llm.context_tokens}', 'User'), then quit and restart Ollama"
        )
        return Result("model context", Status.WARN, detail, hint)

    # --- Speech ---------------------------------------------------------------------------

    async def speech_to_text(self) -> Result:
        stt, started = self.config.stt, time.perf_counter()
        try:
            transcriber = await asyncio.to_thread(self.probes.make_transcriber, self.config)
        except Exception as exc:
            return Result("speech-to-text", Status.FAIL, str(exc), INSTALL_CUDA)
        self._transcriber = transcriber
        device = getattr(transcriber, "device", "fake")
        detail = f"{stt.model} on {device}, ready in {time.perf_counter() - started:.1f} s"
        if self.config.hardware == "nvidia-cuda" and device == "cpu":
            hint = f"`{INSTALL_CUDA}` and update the NVIDIA driver (see the warning above)"
            return Result("speech-to-text", Status.FAIL, f"{detail}: CUDA cannot be used", hint)
        return Result("speech-to-text", Status.OK, detail)

    async def espeak(self) -> Result | None:
        if self.config.tts.backend != "kokoro-onnx":
            return None
        try:
            path = self.probes.find_espeak(self.config.tts.espeak_path)
        except Exception as exc:
            return Result("espeak-ng", Status.FAIL, str(exc), "winget install eSpeak-NG.eSpeak-NG")
        return Result("espeak-ng", Status.OK, path)

    async def speech_synthesis(self) -> Result:
        lang, started = self.config.languages[0], time.perf_counter()
        try:
            synthesizer = await asyncio.to_thread(self.probes.make_synthesizer, self.config)
            chunks = [chunk async for chunk in synthesizer.synthesize(_sample(lang), lang)]
        except Exception as exc:
            return Result("speech synthesis", Status.FAIL, str(exc), INSTALL_VOICE)
        if not chunks:
            return Result("speech synthesis", Status.FAIL, "no audio for a sample sentence")
        samples = np.concatenate([chunk.samples for chunk in chunks])
        self._speech = AudioChunk(samples=samples, sample_rate=chunks[0].sample_rate)
        detail = (
            f"{self.config.tts.backend}, {self._speech.duration_s:.1f} s of speech "
            f"in {time.perf_counter() - started:.1f} s (model load included)"
        )
        return Result("speech synthesis", Status.OK, detail)

    async def round_trip(self) -> Result | None:
        """The sample sentence, synthesized then transcribed: both engines understood."""
        if self._transcriber is None or self._speech is None:
            return None
        if "fake" in (self.config.stt.backend, self.config.tts.backend):
            return Result("speech round trip", Status.OK, "skipped with fake engines")
        lang = self.config.languages[0]
        try:
            heard = await self._transcriber.transcribe(resample(self._speech, STT_RATE), [lang])
        except Exception as exc:
            return Result("speech round trip", Status.FAIL, str(exc))
        said = _words(_sample(lang))
        share = len(said & _words(heard.text)) / len(said)
        detail = f"heard {heard.text!r} ({share:.0%} of the words)"
        status = Status.OK if share >= ROUND_TRIP_MIN_WORDS else Status.WARN
        return Result("speech round trip", status, detail)

    # --- The machine around it ------------------------------------------------------------

    def audio_devices(self) -> Result:
        audio = self.config.audio
        try:
            table = self.probes.query_devices()
            microphone, speaker = (
                devices.select_device(table, audio.input_device, "input", host_api=audio.host_api),
                devices.select_device(
                    table, audio.output_device, "output", host_api=audio.host_api
                ),
            )
        except devices.AudioSupportMissingError as exc:
            return Result("audio devices", Status.FAIL, str(exc), INSTALL_VOICE)
        except devices.AudioDeviceError as exc:
            hint = "`uv run jarvis devices`, then set audio.input_device and audio.output_device"
            return Result("audio devices", Status.FAIL, str(exc), hint)
        detail = f"microphone {microphone.label()}, speaker {speaker.label()}"
        return Result("audio devices", Status.OK, detail)

    async def searxng(self) -> Result:
        url = str(self.config.tools.searxng_url).rstrip("/")
        try:
            found = await self.probes.get_json(f"{url}/search?q=jarvis&format=json")
            count = len(found["results"])
        except Exception as exc:
            hint = "optional: `docker compose up -d --wait`; without it web search says so"
            return Result("web search (SearXNG)", Status.WARN, f"{url}: {exc}", hint)
        return Result("web search (SearXNG)", Status.OK, f"{url}, {count} results for a test")


def _sample(lang: str) -> str:
    return t("check.sample_sentence", lang)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))
