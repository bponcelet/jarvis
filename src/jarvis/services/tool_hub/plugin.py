"""What a plugin provides and receives (tickets P-05, M2-02).

A plugin module exposes a factory, named by the manifest's `entry`, that receives the
`PluginServices` and returns one handler per tool of its manifest. A handler checks its
arguments with a Pydantic model (a `ValidationError` fails the call) and returns a
`ToolOutcome` for every expected failure: it raises only for a bug.

The repository's plugins run the same factory in their own process, as an MCP server
over stdio (`jarvis.services.tool_hub.serve`, ADR 0018).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from jarvis.shared.config import JarvisConfig
from jarvis.shared.events import ToolCall, ToolResult, ToolStatus
from jarvis.shared.i18n import t

if TYPE_CHECKING:
    from jarvis.services.memory.store import FactStore
    from jarvis.services.scheduler.timers import Timers


@dataclass(frozen=True, slots=True)
class ToolContext:
    call_id: str
    conversation_id: str
    profile_id: str | None
    lang: str
    device_id: str | None = None  # where a ring sounds (ADR 0018)
    # "strict" for a child's call (M3-09): what a search shows is filtered. Never the role
    # or the name: a plugin learns only what to filter.
    safe_search: Literal["strict"] | None = None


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
    # `policy` denied the call (M3-04): a turn whose speaker it could not identify asks
    # who is speaking instead of saying the refusal. Not part of the envelope sent on.
    denied: bool = False
    # `policy` wants the person's yes first (M3-06): the call held by the registry, which
    # runs it on that yes (`ToolRegistry.confirm`). Not part of the envelope either.
    awaiting: ToolCall | None = None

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
    # How the plugin's own timers wait (M2-07): tests move time instead.
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    http_transport: httpx.AsyncBaseTransport | None = None  # tests: httpx.MockTransport
    # Tells Jarvis about an event (a ring, a reminder): only under `serve`, ADR 0018.
    publish: Callable[[PluginEvent], Awaitable[None]] | None = None
    # The plugin's own folder, `data/plugins/<id>/`, under `serve` (ADR 0018).
    data_dir: Path | None = None
    # Run when the plugin starts serving, and when it stops (M2-03): restoring timers,
    # closing a database. The registry runs them for an in-process plugin.
    on_start: list[Callable[[], Awaitable[None]]] = field(default_factory=list)
    on_stop: list[Callable[[], Awaitable[None]]] = field(default_factory=list)
    # Started by a data command (`jarvis profile export`, M3-01), maybe beside a running
    # Jarvis: `on_start` is skipped, so nothing is restored, rung or reported twice.
    data_only: bool = False


class SharedClient:
    """One HTTP client per plugin, built at its first request and reused (M2-02).

    Building an `httpx.AsyncClient` loads the certificates: about 150 ms on Windows,
    a hundred times the call itself on the local network.
    """

    def __init__(self, transport: httpx.AsyncBaseTransport | None, **options: Any) -> None:
        self._transport = transport
        self._options = options
        self._client: httpx.AsyncClient | None = None

    def __call__(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(transport=self._transport, **self._options)
        return self._client


class PluginEvent(BaseModel):
    """What a plugin tells Jarvis on its own (ADR 0018): a ring, or a locale message.

    It names a message of the locales and its values, never free text: Jarvis says
    `t(message, lang, **values)`. An event never starts a tool call or a model turn.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    kind: Literal["ring", "message"]
    message: str = Field(pattern=r"^[a-z_]+(\.[a-z_]+)+$")
    values: dict[str, str | int | float] = Field(default_factory=dict, max_length=8)
    lang: str = Field(pattern=r"^[a-z]{2}$")
    # A ring's id: "stop" names it, and a ring that comes after "stop" is ignored.
    ring_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    profile_id: str | None = Field(default=None, max_length=64)
    device_id: str | None = Field(default=None, max_length=64)
    # How long after a ring "stop" still answers it, when longer than Jarvis's default:
    # a reminder is said again only after minutes (M2-07).
    answerable_s: float | None = Field(default=None, gt=0, le=3600)

    def speech(self) -> str:
        return t(self.message, self.lang, **self.values)


Handler = Callable[[dict[str, Any], ToolContext], Awaitable[ToolOutcome]]
Factory = Callable[[PluginServices], Mapping[str, Handler]]


SPEECH_MAX = 480  # under the result envelope's 500 characters


def fit_speech(sentences: Iterable[str]) -> str:
    """The sentences that fit the envelope's speech: a stop that worked is never reported
    as failed for its length."""
    said = ""
    for sentence in sentences:
        longer = f"{said} {sentence}".strip()
        if len(longer) > SPEECH_MAX:
            break
        said = longer
    return said
