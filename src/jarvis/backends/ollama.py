"""What only an Ollama server tells: where the model sits in memory (ticket P-09).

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
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        loaded = await get_json(f"{root}/api/ps")
        entries = loaded.get("models") or []
    except Exception:  # any server, any answer: unknown
        return None
    for entry in entries:
        if model in (entry.get("name"), entry.get("model")):
            size, in_gpu = entry.get("size") or 0, entry.get("size_vram") or 0
            return min(in_gpu / size, 1.0) if size else None
    return None
