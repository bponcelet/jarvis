"""What an in-process plugin provides and receives (ticket P-05).

A plugin module exposes a factory, named by the manifest's `entry`, that receives the
`PluginServices` and returns one handler per tool of its manifest. A handler checks its
arguments with a Pydantic model (a `ValidationError` fails the call) and returns a
`ToolOutcome` for every expected failure: it raises only for a bug.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from jarvis.shared.config import JarvisConfig
from jarvis.shared.events import ToolResult, ToolStatus

if TYPE_CHECKING:
    from jarvis.services.memory.store import FactStore
    from jarvis.services.scheduler.timers import Timers


@dataclass(frozen=True, slots=True)
class ToolContext:
    call_id: str
    conversation_id: str
    profile_id: str | None
    lang: str


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """A tool's answer: the normalised envelope, plus what to say when it is fixed.

    `speech` comes from the locales (`t()`), never from the model: a tool that acts
    (a timer) confirms itself, and only when `status` is `done` (AGENTS rules 6 and 8).
    Without `speech`, the result goes back to the model as data.
    """

    status: ToolStatus
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    speech: str | None = None

    def result(self, *, call_id: str, source: str, lang: str) -> ToolResult:
        return ToolResult(
            call_id=call_id,
            status=self.status,
            summary=self.summary,
            data=self.data,
            source=source,
            lang=lang,
        )


@dataclass(frozen=True, slots=True)
class PluginServices:
    """What plugins may use. The web-search plugin gets no memory or accounts (rule 5)."""

    config: JarvisConfig
    timers: Timers | None = None
    memory: FactStore | None = None  # the household's facts (P-06)
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    http_transport: httpx.AsyncBaseTransport | None = None  # tests: httpx.MockTransport


Handler = Callable[[dict[str, Any], ToolContext], Awaitable[ToolOutcome]]
Factory = Callable[[PluginServices], Mapping[str, Handler]]
