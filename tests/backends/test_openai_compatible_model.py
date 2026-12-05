"""The LLM client against the real Ollama (ticket P-03). Not run in CI: `uv run pytest -m model`.

Needs Ollama running with the model of `config/dev-laptop.yaml` pulled
(`ollama pull mistral-small3.2:24b`); skipped otherwise. Measure latency with the
laptop in its "Performance" profile: in "Silent" the GPU is capped near 40 W.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from pathlib import Path

import httpx
import pytest

from jarvis.backends.openai_compatible import OpenAICompatibleLLM
from jarvis.shared.config import load_config
from jarvis.shared.engines import ChatMessage, ToolSpec

pytestmark = pytest.mark.model

DEV_LAPTOP = Path(__file__).resolve().parents[2] / "config" / "dev-laptop.yaml"
SETTINGS = load_config(DEV_LAPTOP).llm
IDLE_S = 3.0
# Jarvis always sends its own system prompt, which replaces the long default one of the
# Ollama model (about 500 tokens for mistral-small3.2). A short stand-in for the persona:
SYSTEM = ChatMessage(role="system", content="Tu es Jarvis, un assistant vocal familial.")
PROMPTS = [
    "Réponds en une phrase : quelle est la capitale de la Belgique ?",
    "Réponds en une phrase : combien font douze fois douze ?",
    "Réponds en une phrase : quel jour vient après mardi ?",
    "Réponds en une phrase : de quelle couleur est le ciel par beau temps ?",
    "Réponds en une phrase : comment dit-on merci en anglais ?",
]


@pytest.fixture(scope="module")
def ollama_ready() -> None:
    root = SETTINGS.base_url.removesuffix("/v1")
    try:
        tags = httpx.get(f"{root}/api/tags", timeout=3).json()
    except httpx.HTTPError:
        pytest.skip(f"Ollama is not running at {root}")
    if SETTINGS.model not in {model["name"] for model in tags.get("models", [])}:
        pytest.skip(f"model {SETTINGS.model} is not pulled: ollama pull {SETTINGS.model}")


@pytest.fixture
def llm(ollama_ready: None) -> OpenAICompatibleLLM:
    # One client per test: its connection pool belongs to the test's event loop.
    return OpenAICompatibleLLM(SETTINGS)


async def first_token_ms(llm: OpenAICompatibleLLM, prompt: str) -> tuple[float, str]:
    started = time.perf_counter()
    first: float | None = None
    text = ""
    async for delta in llm.stream_chat([SYSTEM, ChatMessage(role="user", content=prompt)]):
        if delta.text:
            first = first if first is not None else (time.perf_counter() - started) * 1000
            text += delta.text
    assert first is not None
    return first, text


async def test_first_token_of_a_short_prompt_is_under_400_ms(llm: OpenAICompatibleLLM) -> None:
    await first_token_ms(llm, "Bonjour")  # loads the model into GPU memory
    timings = []
    for prompt in PROMPTS:
        await asyncio.sleep(IDLE_S)  # as between two spoken questions
        ms, text = await first_token_ms(llm, prompt)
        timings.append(ms)
        assert text.strip()

    median = statistics.median(timings)
    print(
        f"\n{SETTINGS.model}, after {IDLE_S:.0f} s idle: first token median {median:.0f} ms "
        f"({', '.join(f'{t:.0f}' for t in timings)})"
    )
    assert median < 400


async def test_a_french_request_becomes_a_tool_call(llm: OpenAICompatibleLLM) -> None:
    timer = ToolSpec(
        name="set_timer",
        description="Start a kitchen timer for a number of minutes.",
        parameters={
            "type": "object",
            "properties": {"minutes": {"type": "integer", "description": "Duration"}},
            "required": ["minutes"],
        },
    )
    deltas = [
        delta
        async for delta in llm.stream_chat(
            [
                SYSTEM,
                ChatMessage(
                    role="user", content="Mets un minuteur de cinq minutes pour les pâtes."
                ),
            ],
            [timer],
            temperature=0.0,
        )
    ]
    calls = [d.tool_call for d in deltas if d.tool_call is not None]

    assert deltas[-1].finish_reason == "tool_calls"
    assert [(c.name, c.arguments) for c in calls] == [("set_timer", {"minutes": 5})]
