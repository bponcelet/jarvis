"""Playback for the evaluations: the answer is consumed, never played."""

from __future__ import annotations

from collections.abc import AsyncIterable

from jarvis.shared.engines import AudioChunk


class Sink:
    """Consumes the answer as fast as it is synthesized, without a sound card."""

    async def play(self, chunks: AsyncIterable[AudioChunk]) -> bool:
        async for _chunk in chunks:
            pass
        return True

    def stop(self) -> None:
        pass
