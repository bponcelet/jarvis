"""Where Ollama holds the model (ticket P-09)."""

from __future__ import annotations

from typing import Any

from jarvis.backends.ollama import context_length, gpu_memory, gpu_share


def answering(answer: Any, asked: list[str]) -> Any:
    async def get_json(url: str) -> Any:
        asked.append(url)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return get_json


async def test_share_of_the_model_in_gpu_memory() -> None:
    asked: list[str] = []
    loaded = {
        "models": [
            {"name": "other", "size": 10, "size_vram": 0},
            {"name": "m:24b", "model": "m:24b", "size": 20, "size_vram": 15},
        ]
    }
    assert await gpu_share("http://localhost:11434/v1/", "m:24b", answering(loaded, asked)) == 0.75
    assert asked == ["http://localhost:11434/api/ps"]


async def test_gpu_memory_of_the_model_in_bytes() -> None:
    loaded = {"models": [{"name": "m:24b", "size": 20, "size_vram": 15}]}
    assert await gpu_memory("http://h:11434/v1", "m:24b", answering(loaded, [])) == 15
    assert await gpu_memory("http://h/v1", "m", answering({"models": []}, [])) is None


async def test_unknown_when_not_loaded_or_not_ollama() -> None:
    assert await gpu_share("http://h/v1", "m", answering({"models": []}, [])) is None
    assert await gpu_share("http://h/v1", "m", answering(ConnectionError("no"), [])) is None
    assert await gpu_share("http://h/v1", "m", answering(["not", "a", "dict"], [])) is None


async def test_context_the_model_was_loaded_with() -> None:
    # Ollama ignores `num_ctx` on its OpenAI-compatible API: only this tells (M1-04).
    loaded = {"models": [{"name": "m:24b", "size": 20, "size_vram": 15, "context_length": 32768}]}
    assert await context_length("http://h:11434/v1", "m:24b", answering(loaded, [])) == 32768
    assert await context_length("http://h/v1", "m:24b", answering({"models": []}, [])) is None
    older = {"models": [{"name": "m:24b", "size": 20, "size_vram": 15}]}
    assert await context_length("http://h/v1", "m:24b", answering(older, [])) is None
