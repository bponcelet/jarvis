"""`uv run jarvis check` (ticket P-09): every prerequisite, with what to do when one fails.

The probes are fakes: no model, GPU, sound card or network.
"""

from __future__ import annotations

import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from jarvis.backends.fake import FakeLLM, FakeSynthesizer, FakeTranscriber
from jarvis.check import Probes, run_checks
from jarvis.satellite.devices import AudioSupportMissingError
from jarvis.shared.config import (
    AudioSettings,
    HouseholdSettings,
    JarvisConfig,
    LLMSettings,
    MemorySettings,
    PersonalitySettings,
)
from jarvis.shared.engines import AudioChunk
from jarvis.shared.i18n import t

from .satellite.fakes import device_table

ROOT = Path(__file__).resolve().parents[1]
OLLAMA = "http://localhost:11434"
SEARXNG = "http://localhost:8888"


def configuration(folder: Path, **changes: Any) -> JarvisConfig:
    settings: dict[str, Any] = {
        "hardware": "nvidia-cuda",
        "llm": LLMSettings(model="mistral-small3.2:24b"),
        "audio": AudioSettings(host_api="wasapi"),
        "household": HouseholdSettings(latitude=50.85, longitude=4.35),
        "personality": PersonalitySettings(core_path=str(ROOT / "personality" / "core.md")),
        "memory": MemorySettings(db_path=str(folder / "memory.sqlite3")),
    }
    return JarvisConfig(**(settings | changes))


class Speech(FakeSynthesizer):
    """Speech that is not silence, so the fake transcriber hears it."""

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        async for chunk in super().synthesize(text, lang, voice):
            yield AudioChunk(chunk.samples + 0.3, chunk.sample_rate)


class GpuTranscriber(FakeTranscriber):
    def __init__(self, text: str, device: str = "cuda") -> None:
        super().__init__(text=text)
        self.device = device


def server(**overrides: Any) -> dict[str, Any]:
    """Answers of Ollama and SearXNG, by URL; an exception is raised instead of returned."""
    model = "mistral-small3.2:24b"
    return {
        f"{OLLAMA}/v1/models": {"data": [{"id": model}, {"id": "qwen3.6:27b"}]},
        f"{OLLAMA}/api/ps": {
            "models": [{"name": model, "size": 100, "size_vram": 100, "context_length": 16384}]
        },
        f"{SEARXNG}/search?q=jarvis&format=json": {"results": [{"url": "https://example.org"}]},
    } | overrides


def probes(answers: dict[str, Any] | None = None, **changes: Any) -> Probes:
    answers = server() if answers is None else answers

    async def get_json(url: str) -> Any:
        answer = answers.get(url, ConnectionError("connection refused"))
        if isinstance(answer, Exception):
            raise answer
        return answer

    sample = t("check.sample_sentence", "fr")
    fakes: dict[str, Any] = {
        "get_json": get_json,
        "query_devices": device_table,
        "make_llm": lambda config: FakeLLM("Prêt."),
        "make_transcriber": lambda config: GpuTranscriber(sample),
        "make_synthesizer": lambda config: Speech(),
        "find_espeak": lambda configured: "C:/Program Files/eSpeak NG/espeak-ng.exe",
    }
    return Probes(**(fakes | changes))


async def check(config: JarvisConfig, fakes: Probes) -> tuple[int, str]:
    out = io.StringIO()
    code = await run_checks(config, fakes, out=out)
    return code, out.getvalue()


def line(printed: str, name: str) -> str:
    (found,) = [row for row in printed.splitlines() if f" {name}:" in row]
    return found


async def test_everything_ok(tmp_path: Path) -> None:
    code, printed = await check(configuration(tmp_path), probes())
    assert code == 0
    assert printed.rstrip().endswith("Every prerequisite is OK.")
    for name in [
        "personality core",
        "remembered facts",
        "household location",
        "language model server",
        "language model answer",
        "model in GPU memory",
        "model context",
        "speech-to-text",
        "espeak-ng",
        "speech synthesis",
        "speech round trip",
        "audio devices",
        "web search (SearXNG)",
    ]:
        assert line(printed, name).startswith("OK "), name
    assert "'Prêt.'" in line(printed, "language model answer")
    assert "on cuda" in line(printed, "speech-to-text")
    assert "100% of the words" in line(printed, "speech round trip")


async def test_ollama_not_running_fails_once_with_a_hint(tmp_path: Path) -> None:
    code, printed = await check(
        configuration(tmp_path),
        probes(
            server(
                **{
                    f"{OLLAMA}/v1/models": ConnectionError("connection refused"),
                }
            )
        ),
    )
    assert code == 1
    assert line(printed, "language model server").startswith("FAIL")
    assert "start Ollama" in printed
    assert "language model answer" not in printed  # not tried: it would fail the same way


async def test_a_model_not_pulled_gives_the_command(tmp_path: Path) -> None:
    answers = server(**{f"{OLLAMA}/v1/models": {"data": [{"id": "qwen3.6:27b"}]}})
    code, printed = await check(configuration(tmp_path), probes(answers))
    assert code == 1
    assert "-> ollama pull mistral-small3.2:24b" in printed


async def test_a_model_that_cannot_answer_fails(tmp_path: Path) -> None:
    fakes = probes(make_llm=lambda config: FakeLLM(available=False))
    code, printed = await check(configuration(tmp_path), fakes)
    assert code == 1 and line(printed, "language model answer").startswith("FAIL")


async def test_a_context_other_than_configured_gives_the_ollama_setting(tmp_path: Path) -> None:
    # Ollama's OpenAI-compatible API ignores `num_ctx`: its own setting decides (M1-04).
    loaded = {"name": "mistral-small3.2:24b", "size": 100, "size_vram": 100}
    loaded["context_length"] = 32768
    answers = server(**{f"{OLLAMA}/api/ps": {"models": [loaded]}})
    code, printed = await check(configuration(tmp_path), probes(answers))
    assert code == 0
    found = line(printed, "model context")
    assert found.startswith("WARN")
    assert "32768 tokens, llm.context_tokens is 16384" in found
    command = "[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH', '16384', 'User')"
    assert command in printed


async def test_an_unknown_context_is_not_reported(tmp_path: Path) -> None:
    older = {"name": "mistral-small3.2:24b", "size": 100, "size_vram": 100}
    answers = server(**{f"{OLLAMA}/api/ps": {"models": [older]}})
    code, printed = await check(configuration(tmp_path), probes(answers))
    assert code == 0
    assert "model context" not in printed


async def test_transcription_on_the_cpu_with_an_nvidia_gpu_fails(tmp_path: Path) -> None:
    sample = t("check.sample_sentence", "fr")
    fakes = probes(make_transcriber=lambda config: GpuTranscriber(sample, device="cpu"))
    code, printed = await check(configuration(tmp_path), fakes)
    assert code == 1
    assert "CUDA cannot be used" in line(printed, "speech-to-text")
    assert "--extra cuda" in printed


async def test_transcription_on_the_cpu_is_fine_without_a_gpu(tmp_path: Path) -> None:
    sample = t("check.sample_sentence", "fr")
    fakes = probes(make_transcriber=lambda config: GpuTranscriber(sample, device="cpu"))
    code, printed = await check(configuration(tmp_path, hardware="cpu"), fakes)
    assert code == 0
    assert "model in GPU memory" not in printed


async def test_missing_espeak_fails_with_the_install_command(tmp_path: Path) -> None:
    def missing(configured: str | None) -> str:
        raise RuntimeError("espeak-ng not found")

    code, printed = await check(configuration(tmp_path), probes(find_espeak=missing))
    assert code == 1
    assert "winget install eSpeak-NG.eSpeak-NG" in printed


async def test_misheard_speech_is_a_warning(tmp_path: Path) -> None:
    fakes = probes(make_transcriber=lambda config: GpuTranscriber("tout autre chose"))
    code, printed = await check(configuration(tmp_path), fakes)
    assert code == 0
    assert line(printed, "speech round trip").startswith("WARN")


async def test_a_wrong_microphone_fails_and_points_to_jarvis_devices(tmp_path: Path) -> None:
    config = configuration(tmp_path, audio=AudioSettings(host_api="wasapi", input_device="Nope"))
    code, printed = await check(config, probes())
    assert code == 1
    assert "uv run jarvis devices" in printed


async def test_no_voice_extra_fails_with_the_install_command(tmp_path: Path) -> None:
    def no_sound() -> Any:
        raise AudioSupportMissingError("sounddevice is not installed")

    code, printed = await check(configuration(tmp_path), probes(query_devices=no_sound))
    assert code == 1
    assert "uv sync --extra voice" in line(printed, "audio devices") + printed


async def test_optional_parts_are_warnings(tmp_path: Path) -> None:
    answers = server(
        **{
            f"{OLLAMA}/api/ps": {
                "models": [{"name": "mistral-small3.2:24b", "size": 10, "size_vram": 6}]
            },
            f"{SEARXNG}/search?q=jarvis&format=json": ConnectionError("connection refused"),
        }
    )
    config = configuration(tmp_path, household=HouseholdSettings())
    code, printed = await check(config, probes(answers))
    assert code == 0
    assert line(printed, "household location").startswith("WARN")
    assert "60% in GPU memory" in line(printed, "model in GPU memory")
    assert line(printed, "web search (SearXNG)").startswith("WARN")
    assert printed.rstrip().endswith("0 failed, 3 warnings (see docs/getting-started-windows.md).")


async def test_a_missing_personality_core_fails(tmp_path: Path) -> None:
    config = configuration(
        tmp_path, personality=PersonalitySettings(core_path=str(tmp_path / "core.md"))
    )
    code, printed = await check(config, probes())
    assert code == 1 and line(printed, "personality core").startswith("FAIL")


async def test_fake_engines_need_no_server(tmp_path: Path) -> None:
    config = configuration(
        tmp_path,
        hardware="cpu",
        llm=LLMSettings(model="m", backend="fake"),
    )
    code, printed = await check(config, probes(answers={}, make_llm=lambda config: FakeLLM()))
    assert line(printed, "language model server").startswith("OK")
    assert code == 0


async def test_no_speech_is_a_failure(tmp_path: Path) -> None:
    class Mute(FakeSynthesizer):
        async def synthesize(
            self, text: str, lang: str, voice: str | None = None
        ) -> AsyncIterator[AudioChunk]:
            return
            yield  # an async generator that yields nothing

    code, printed = await check(configuration(tmp_path), probes(make_synthesizer=lambda c: Mute()))
    assert code == 1 and line(printed, "speech synthesis").startswith("FAIL")
