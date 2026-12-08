"""What only an Ollama server tells: where the model sits in memory, and with which context
(tickets P-09, M1-02, M1-04).

Ollama serves the OpenAI-compatible API under `/v1`, and its own API next to it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

GetJson = Callable[[str], Awaitable[Any]]


async def gpu_share(base_url: str, model: str, get_json: GetJson) -> float | None:
    """Share of `model` held in GPU memory (0 to 1), from `/api/ps`.

    None when it is unknown: not an Ollama server, or the model is not loaded.
    """
    entry = await _loaded(base_url, model, get_json)
    if entry is None:
        return None
    size, in_gpu = entry.get("size") or 0, entry.get("size_vram") or 0
    return min(in_gpu / size, 1.0) if size else None


async def gpu_memory(base_url: str, model: str, get_json: GetJson) -> int | None:
    """Bytes of GPU memory `model` holds, context included; None when unknown."""
    entry = await _loaded(base_url, model, get_json)
    in_gpu = entry.get("size_vram") if entry is not None else None
    return in_gpu if isinstance(in_gpu, int) else None


async def context_length(base_url: str, model: str, get_json: GetJson) -> int | None:
    """Tokens of context `model` was loaded with; None when unknown.

    Ollama's OpenAI-compatible API ignores `num_ctx`: the server's OLLAMA_CONTEXT_LENGTH
    (by default sized from the GPU memory) decides, so this is the only way to know.
    """
    entry = await _loaded(base_url, model, get_json)
    tokens = entry.get("context_length") if entry is not None else None
    return tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else None


async def _loaded(base_url: str, model: str, get_json: GetJson) -> dict[str, Any] | None:
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        loaded = await get_json(f"{root}/api/ps")
        entries = loaded.get("models") or []
    except Exception:  # any server, any answer: unknown
        return None
    for entry in entries:
        if isinstance(entry, dict) and model in (entry.get("name"), entry.get("model")):
            return entry
    return None
