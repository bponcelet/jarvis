"""The tool registry: `tool-hub` in the Jarvis process (tickets P-05, M2-02).

It loads the plugins of `plugins/*/manifest.yaml` (MCP servers over stdio, through a
`PluginHost`, or in-process factories for tests), offers the model the tools `policy`
offers, the same whoever speaks (M3-04; at most 20, the nearest to the request: M2-01,
M2-05, M2-07), and runs a call only with an `allowed` decision for that very call, checked again at
execution (AGENTS rule 3), and writes every decision and execution to the action log
(M3-05, `audit`). Every outcome uses the normalised envelope. Logs hold ids,
tool names, decisions and statuses: never the arguments, which may be personal (a search,
a timer label).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import importlib
import logging
import re
import time
import uuid
from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import ValidationError

from jarvis.services.policy.policy import KEYBOARD, GrantRefused, Policy
from jarvis.services.tool_hub.approvals import (
    Answered,
    ApprovalEnd,
    ApprovalRequest,
    ApprovalResult,
    Approver,
)
from jarvis.services.tool_hub.audit import (
    HIDDEN_TOOL,
    IDS_ONLY,
    INTERRUPTED,
    LOG_UNAVAILABLE,
    NO_PARENT,
    NOT_AN_OBJECT,
    REFUSED,
    UNKNOWN_TOOL,
    ActionLogError,
    ActionRecorder,
    logged_arguments,
)
from jarvis.services.tool_hub.control import CONTROL, HALT, PAUSE_WAIT_MS, RESUME, PauseKeeper
from jarvis.services.tool_hub.manifest import (
    PLUGINS_DIR,
    ManifestError,
    PluginManifest,
    ToolManifest,
    load_manifests,
)
from jarvis.services.tool_hub.plugin import (
    Factory,
    Handler,
    PluginEvent,
    PluginServices,
    ToolContext,
    ToolOutcome,
)
from jarvis.services.tool_hub.stdio import EventSink, PluginHost
from jarvis.shared.engines import (
    Embedder,
    EngineUnavailableError,
    ToolCallRequest,
    ToolSpec,
)
from jarvis.shared.events import ActionDecision, Decision, Role, ToolCall, ToolStatus
from jarvis.shared.i18n import mentions, placeholders, t, template

log = logging.getLogger(__name__)

# Beyond it, each turn chooses its tools; until then all are offered, the prompt stays the
# same and the model's cache holds (ADR 0004, amended in M2-05: choosing cost ~380 ms).
MAX_TOOLS = 20
# Calls refused until the person's yes (M3-06), the latest only: one is asked at a time.
MAX_AWAITING = 8
# An argument restated before an irreversible action is cut, and said to be: the model
# wrote it.
RESTATED_CHARS = 60
# How long a call refused waits for its yes, then is dropped; None: as long as a grant
# of the registry's `policy` lasts.
HOLD_S: float | None = None
# "Stop everything" (M3-07): the reasons logged, and how long it waits for the cancelled
# calls to write their lines.
STOPPED = "stopped: stop everything"
STOPPED_RUNNING = "interrupted by stop everything"
HALT_WAIT_S = 0.5
# A parent's approval (M3-08): how long a call waits for it, and how many wait at once
# (beyond, the oldest expires).
APPROVAL_S = 600.0
MAX_APPROVING = 16
# The summary of a call asked of the parents (M3-08): the turn runs nothing after it,
# and the model is not asked again, as for a call waiting for its yes.
APPROVAL_ASKED = "waiting for a parent's approval"


@dataclass(frozen=True, slots=True)
class _Tool:
    manifest: ToolManifest
    plugin: PluginManifest
    handler: Handler


# Jarvis's own control tools (M3-07): never cut by a halt, never "an action under way".
CONTROL_TOOLS = frozenset(tool.name for tool in CONTROL.tools)

# When the wake word of a "stop everything" was heard, for its handler (its own task).
_CUT_SINCE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "jarvis_cut_since", default=None
)


class ToolRegistry:
    def __init__(
        self,
        policy: Policy,
        plugins: Sequence[tuple[PluginManifest, Mapping[str, Handler]]],
        *,
        embedder: Embedder | None = None,
        max_per_turn: int = MAX_TOOLS,
        host: PluginHost | None = None,
        action_log: ActionRecorder | None = None,
        pause: PauseKeeper | None = None,
        approval_s: float = APPROVAL_S,
    ) -> None:
        """`pause`: the household's pause; with it, Jarvis's own "stop everything" is
        built in (M3-07, ADR 0018 amended). Without it (evaluations, commands), not.
        `approval_s`: how long a call waits for a parent's approval (M3-08)."""
        self._policy = policy
        self._log = action_log  # every decision and execution (M3-05); None in evals
        self.host = host  # the stdio plugins' processes (M2-02)
        self._owns_host = False  # `aclose` stops only a host this registry made
        self._services: PluginServices | None = None  # in-process plugins' start/stop hooks
        self._on_event: EventSink | None = None
        self._embedder = embedder
        self._max = max_per_turn
        self._vectors: dict[str, npt.NDArray[np.float32]] = {}  # per tool, once
        self._embedding = asyncio.Lock()
        self._warned = False
        self._tools: dict[str, _Tool] = {}
        # Call id -> the call and until when (monotonic), waiting for its yes (M3-06).
        self._awaiting: dict[str, _Held] = {}
        # Call id -> the call and its handler's task while it runs: "stop everything"
        # cancels them (M3-07).
        self._running: dict[str, tuple[ToolCall, asyncio.Task[ToolOutcome]]] = {}
        self._halting: set[asyncio.Task[ToolOutcome]] = set()
        # The calls halts denied, for a late yes (the last `MAX_AWAITING`), and how many
        # halts there were: a turn tells from it that everything stopped during its round.
        self._stopped: dict[str, _Held] = {}
        self._halts = 0
        # The calls a barge-in cancelled (id, tool, when, monotonic): the "stop everything"
        # said after the wake word reports them, as it reports the calls it cuts itself.
        self._cut: list[tuple[str, str, float]] = []
        self._shielded: set[asyncio.Task[tuple[ToolManifest | None, ToolOutcome]]] = set()
        # The halts' own handlers still running: a resume waits for their pause's write.
        self._pausing: set[asyncio.Task[Any]] = set()
        # Parents' approvals (M3-08): the phones that ask them (the Telegram channel), who
        # hears the result (the requester's satellite), and the calls that wait, by
        # approval id; the decision line each call's approval refers to, by call id.
        self.approver: Approver | None = None
        self.on_approval_result: Callable[[ApprovalResult], Coroutine[Any, Any, None]] | None = None
        self._approval_s = approval_s
        self._approving: dict[str, _Approval] = {}
        self._approval_lines: dict[str, str | None] = {}
        self._notifying: set[asyncio.Task[Any]] = set()
        self._approved: set[asyncio.Task[None]] = set()  # calls a parent allowed, running
        self._closing = False  # `aclose` began
        if pause is not None:
            own = {HALT: self._halting_handler(pause), RESUME: self._resuming_handler(pause)}
            plugins = [*plugins, (CONTROL, own)]
        for plugin, handlers in plugins:
            names = {tool.name for tool in plugin.tools}
            missing, extra = names - handlers.keys(), handlers.keys() - names
            if missing or extra:
                raise ManifestError(
                    f"plugin {plugin.id}: tools without a handler {sorted(missing)}, "
                    f"handlers without a tool {sorted(extra)}"
                )
            for tool in plugin.tools:
                if tool.model_name in self._tools:  # one would run as the other
                    raise ManifestError(f"plugin {plugin.id}: tool {tool.name} exists already")
                self._tools[tool.model_name] = _Tool(tool, plugin, handlers[tool.name])
        self._resolvers = {
            tool.manifest.resolve for tool in self._tools.values() if tool.manifest.resolve
        }

    @classmethod
    def load(
        cls,
        services: PluginServices,
        *,
        directory: Path = PLUGINS_DIR,
        policy: Policy | None = None,
        without: Collection[str] = (),
        embedder: Embedder | None = None,
        max_per_turn: int = MAX_TOOLS,
        host: PluginHost | None = None,
        in_process: bool | Collection[str] = False,
        action_log: ActionRecorder | None = None,
        pause: PauseKeeper | None = None,
        approval_s: float = APPROVAL_S,
    ) -> ToolRegistry:
        """The plugins of `directory`, except the ids in `without`.

        Stdio plugins run in `host`'s processes, started at the first call or with
        `start()`. Without a host, the registry makes its own, closed by `aclose()`.
        `in_process=True` (tests only) runs a stdio plugin's `entry` in this process; a
        collection of ids does it for those plugins only (the evaluations' timers and
        memory, whose state each case sets).
        """
        if isinstance(in_process, str):
            raise TypeError("in_process: a bool or a collection of plugin ids, not a string")
        owned = False
        sinks: list[ToolRegistry] = []  # the registry, once built: in-process events go to it
        manifests = load_manifests(directory)
        unknown = set(without) - {manifest.id for manifest in manifests}
        if unknown:
            raise ManifestError(f"no plugin {sorted(unknown)} in {directory}")
        plugins: list[tuple[PluginManifest, Mapping[str, Handler]]] = []
        for manifest in manifests:
            if manifest.id in without:
                log.info("plugin %s left out", manifest.id)
                continue
            here = in_process is True or (
                not isinstance(in_process, bool) and manifest.id in in_process
            )
            if manifest.transport == "stdio" and not (here and manifest.entry):
                if host is None:
                    host, owned = PluginHost(services.config), True
                plugins.append((manifest, host.handlers(manifest)))
                continue
            assert manifest.entry is not None  # checked by the manifest
            module_name, _, function = manifest.entry.partition(":")
            factory: Factory = getattr(importlib.import_module(module_name), function)
            own = services
            if manifest.events and services.publish is None:
                # Its events reach `on_event` as a stdio plugin's do (M2-03).
                own = dataclasses.replace(services, publish=_Publisher(sinks, manifest.id))
            plugins.append((manifest, factory(own)))
        registry = cls(
            policy or Policy(),
            plugins,
            embedder=embedder,
            max_per_turn=max_per_turn,
            host=host,
            action_log=action_log,
            pause=pause,
            approval_s=approval_s,
        )
        sinks.append(registry)
        registry._owns_host = owned
        registry._services = services
        log.info("tools ready: %s", ", ".join(tool.manifest.name for tool in registry._all()))
        return registry

    def specs(
        self, profile_id: str | None, request: str | None = None, lang: str = "fr"
    ) -> list[ToolSpec]:
        """Every tool `policy` offers this profile, in load order: what Jarvis can do.
        Offered is not allowed: the offer is the same whoever speaks (a tool some role,
        or a member a parent opened its cell for, may use), and `policy` decides each
        call, again at execution (M3-04). The cells are read once for the whole list.

        With `request`, a tool with `offered_when` is kept only if the request holds one
        of its phrases: the model cannot call it on its own initiative. What one turn
        offers the model is `offered`, at most `max_per_turn` of these.
        """
        cells = self._policy.snapshot()
        allowed = [
            ToolSpec(tool.manifest.model_name, tool.manifest.description, tool.manifest.parameters)
            for tool in self._all()
            if not tool.manifest.hidden  # stop, export, erase: Jarvis calls them itself
            and self._policy.offers_from(tool.manifest, cells)
            and (
                request is None
                or tool.manifest.offered_when is None
                or mentions(
                    request,
                    tool.manifest.offered_when,
                    lang,
                    outranked_by=tool.manifest.outranked_by or (),
                )
            )
        ]
        return allowed

    async def offered(
        self,
        profile_id: str | None,
        request: str,
        lang: str,
        *,
        keep: Collection[str] = (),
    ) -> list[ToolSpec]:
        """The tools of one turn (M2-01): every allowed one within the budget, otherwise
        the nearest to `request`.

        Always among them, first: the tools whose `offered_when` phrase the request holds,
        then those in `keep` (called in the conversation's kept turns: "et annule-le").
        They count within the budget. The result keeps the load order, so the prompt
        changes as little as possible from one turn to the next.
        """
        allowed = self.specs(profile_id, request, lang)
        if len(allowed) <= self._max:
            return allowed
        names = [spec.name for spec in allowed]
        asked = [n for n in names if self._tools[n].manifest.offered_when is not None]
        chosen = list(dict.fromkeys([*asked, *(n for n in keep if n in names)]))[: self._max]
        rest = [n for n in names if n not in chosen]
        room = self._max - len(chosen)
        if room > 0:
            chosen += await self._nearest(request, rest, room)
        kept = set(chosen)
        return [spec for spec in allowed if spec.name in kept]

    @property
    def max_per_turn(self) -> int:
        return self._max

    @property
    def chooses(self) -> bool:
        """Whether turns choose their tools: more loaded tools than the budget, and an
        embedder to choose with."""
        offerable = [tool for tool in self._all() if not tool.manifest.hidden]
        return self._embedder is not None and len(offerable) > self._max

    async def start(self) -> None:
        """Start the stdio plugins now, not at their first call (M2-02), and run the
        in-process plugins' start hooks (M2-03)."""
        if self._services is not None:
            hooks, self._services.on_start[:] = list(self._services.on_start), []
            for hook in hooks:  # once: a second `start` must not restore twice
                await hook()
        if self.host is not None:
            await self.host.start()

    async def aclose(self) -> None:
        """Stop the stdio plugins' processes, if this registry started its own host, and
        run the in-process plugins' stop hooks. The approvals under way are refused
        first, as after a restart: no answer runs against plugins that stop."""
        self._closing = True  # no approval is asked, nor answered, any more
        for approval_id, waiting in list(self._approving.items()):
            # Recorded only: the phones' channel stops with Jarvis, and a late press on
            # their buttons is refused (ADR 0021).
            waiting.timer.cancel()
            with contextlib.suppress(ActionLogError):
                self._record(approval_id, "expired", None)
        self._approving.clear()
        # An approved call still running is given the halt's time, then cut (its effect
        # unknown, told so); then the notifications get as long.
        if self._approved:
            await asyncio.wait(set(self._approved), timeout=HALT_WAIT_S)
            for task in list(self._approved):
                task.cancel()
            # A handler that holds on is not waited, as for "stop everything".
            await asyncio.wait(set(self._approved), timeout=HALT_WAIT_S)
        if self._notifying:
            await asyncio.wait(set(self._notifying), timeout=HALT_WAIT_S)
        if self._services is not None:
            hooks, self._services.on_stop[:] = list(self._services.on_stop), []
            for hook in hooks:
                try:
                    await hook()
                except Exception as exc:
                    log.warning("a plugin did not stop cleanly (%s)", type(exc).__name__)
        if self.host is not None and self._owns_host:
            await self.host.aclose()

    @property
    def on_event(self) -> EventSink | None:
        """Where the plugins' events go (a ring, ADR 0018), in process or not."""
        return self._on_event

    @on_event.setter
    def on_event(self, sink: EventSink | None) -> None:
        self._on_event = sink
        if self.host is not None:
            self.host.on_event = sink

    def stop_tools(self) -> dict[str, str]:
        """Each loaded plugin's tool that stops its rings ("stop", ADR 0018)."""
        return {
            tool.plugin.id: tool.plugin.stop for tool in self._all() if tool.plugin.stop is not None
        }

    async def stop(
        self,
        plugin_id: str,
        ring_ids: Collection[str],
        *,
        conversation_id: str,
        profile_id: str | None,
        lang: str,
        role: Role | None,
    ) -> ToolOutcome | None:
        """ "Stop" for one plugin's rings, through `policy` like any call (ADR 0018)."""
        name = self.stop_tools().get(plugin_id)
        if name is None:
            return None
        request = ToolCallRequest(
            id=f"stop_{uuid.uuid4().hex[:12]}",
            name=name.replace(".", "_"),
            arguments={"ring_ids": sorted(ring_ids)},
        )
        _, outcome = await self._run(
            request,
            conversation_id=conversation_id,
            profile_id=profile_id,
            lang=lang,
            role=role,
        )
        return outcome

    @property
    def can_stop_everything(self) -> bool:
        """Jarvis's own "stop everything" is built in (the household's pause was given)."""
        found = self._tools.get(HALT.replace(".", "_"))
        return found is not None and found.plugin is CONTROL

    async def stop_everything(
        self,
        *,
        conversation_id: str,
        lang: str,
        profile_id: str | None = None,
        role: Role | None = None,
        cut_since: float | None = None,
    ) -> ToolOutcome | None:
        """ "Stop everything" (M3-07), through `policy` and the action log like any call.
        Never waits for the speaker: anyone may stop Jarvis. `cut_since` (monotonic):
        when the wake word was heard (its barge-in cuts the current call before the words
        come); the calls a barge-in cancelled since are reported too. None when it is not
        built in (no `pause`).

        Shielded: a barge-in while it halts (a second "Jarvis") cancels the caller, not
        the halt, whose pause is still written."""
        if not self.can_stop_everything:
            return None
        request = ToolCallRequest(
            id=f"halt_{uuid.uuid4().hex[:12]}",
            name=HALT.replace(".", "_"),
            arguments={"what": "everything"},
        )
        token = _CUT_SINCE.set(cut_since)  # copied into the call's task, for its handler
        try:
            running = asyncio.ensure_future(
                self._run(
                    request,
                    conversation_id=conversation_id,
                    profile_id=profile_id,
                    lang=lang,
                    role=role,
                )
            )
        finally:
            _CUT_SINCE.reset(token)
        self._shielded.add(running)  # kept until it ends, its caller cancelled or not
        running.add_done_callback(self._shielded.discard)
        _, outcome = await asyncio.shield(running)
        return outcome

    def _halting_handler(self, keeper: PauseKeeper) -> Handler:
        async def halt(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            task = asyncio.current_task()
            if task is not None:
                self._pausing.add(task)
                task.add_done_callback(self._pausing.discard)
            now = datetime.now(UTC)
            keeper.hold_pause(now)  # at once: no initiative from now, written or not
            halted = await self.halt(lang=context.lang, cut_since=_CUT_SINCE.get())
            sentences = [t("halt.done", context.lang)]
            if len(halted.interrupted) == 1:
                sentences.append(t("tool.interrupted", context.lang))
            elif halted.interrupted:
                count = len(halted.interrupted)
                sentences.append(t("halt.interrupted_many", context.lang, count=count))
            data: dict[str, Any] = {
                "denied": len(halted.denied),
                "interrupted": len(halted.interrupted),
            }
            try:
                since = keeper.pause(now=now, wait_ms=PAUSE_WAIT_MS)
            except Exception as exc:  # the database: said, and held until the restart
                log.warning("stop everything: the pause was not written (%s)", type(exc).__name__)
                sentences.append(t("halt.not_saved", context.lang))
                summary = f"halted; the pause holds in memory only ({type(exc).__name__})"
                return ToolOutcome(ToolStatus.FAILED, summary, data, speech=" ".join(sentences))
            sentences.append(t("halt.paused", context.lang))
            data["paused_since"] = since
            return ToolOutcome(ToolStatus.DONE, "halted and paused", data, " ".join(sentences))

        return halt

    async def resume(
        self,
        *,
        conversation_id: str,
        lang: str,
        profile_id: str | None = None,
        role: Role | None = None,
    ) -> ToolOutcome | None:
        """ "Reprends" (M3-07 PR 4): lift the pause, through `policy` (a parent's) and the
        action log like any call. None when it is not built in (no `pause`)."""
        if not self.can_stop_everything:
            return None
        request = ToolCallRequest(
            id=f"resume_{uuid.uuid4().hex[:12]}",
            name=RESUME.replace(".", "_"),
            arguments={"what": "initiatives"},
        )
        _, outcome = await self._run(
            request, conversation_id=conversation_id, profile_id=profile_id, lang=lang, role=role
        )
        return outcome

    def _resuming_handler(self, keeper: PauseKeeper) -> Handler:
        async def resume(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            # A halt still waiting for its calls to stop writes its pause after: lifted
            # once written, never written again after "reprends". A halt that starts
            # while this waits spares it (a control tool): with one Talk, its press has
            # already cut this turn; a second input (a satellite, M6) would need it cut.
            pausing = [task for task in self._pausing if not task.done()]
            if pausing:
                await asyncio.wait(pausing)
            try:
                since = keeper.resume(logged=False, wait_ms=PAUSE_WAIT_MS)
            except Exception as exc:  # the database: still paused, said
                log.warning("resume: the pause was not lifted (%s)", type(exc).__name__)
                summary = f"still paused ({type(exc).__name__})"
                return ToolOutcome(
                    ToolStatus.FAILED, summary, speech=t("resume.not_saved", context.lang)
                )
            if since is None:
                return ToolOutcome(
                    ToolStatus.DONE, "not paused", speech=t("resume.not_paused", context.lang)
                )
            data = {"paused_since": since}
            return ToolOutcome(
                ToolStatus.DONE, "resumed", data, speech=t("resume.done", context.lang)
            )

        return resume

    def export_tools(self) -> dict[str, str]:
        """Each loaded plugin's hidden tool that exports a person's data (ADR 0018)."""
        return {
            tool.plugin.id: tool.manifest.model_name
            for tool in self._all()
            if tool.manifest.hidden and tool.manifest.name.endswith(".export")
        }

    async def export(self, plugin_id: str, profile_id: str, *, lang: str) -> ToolOutcome | None:
        """A person's data in one plugin, for the right to their data (M3-01). Called as
        the keyboard (`KEYBOARD`, a parent), through `policy` and the action log like any
        call; the person is only the tool's argument, so a guest's export is not denied."""
        name = self.export_tools().get(plugin_id)
        if name is None:
            return None
        request = ToolCallRequest(
            id=f"export_{uuid.uuid4().hex[:12]}", name=name, arguments={"profile_id": profile_id}
        )
        _, outcome = await self._run(
            request, conversation_id="c_keyboard", profile_id=KEYBOARD, lang=lang, role="parent"
        )
        return outcome

    def erase_tools(self) -> dict[str, str]:
        """Each loaded plugin's hidden tool that erases a person's data (ADR 0018)."""
        return {
            tool.plugin.id: tool.manifest.model_name
            for tool in self._all()
            if tool.manifest.hidden and tool.manifest.name.endswith(".erase")
        }

    async def erase(
        self, plugin_id: str, profile_id: str, *, lang: str, yes_from: str
    ) -> ToolOutcome | None:
        """Erase a person's data in one plugin, for the right to erasure (M3-06). Called
        as the keyboard (a parent), like `export`. The tool is irreversible, so `policy`
        holds it for a confirmation: the caller already heard a person's yes (`jarvis
        profile erase` asks its own "y/N") and names who gave it, `yes_from`; that yes
        becomes the grant of this very call, logged with the second decision. No default:
        a caller without a yes has none to name. None for a plugin without an erase tool."""
        name = self.erase_tools().get(plugin_id)
        if name is None:
            return None
        request = ToolCallRequest(
            id=f"erase_{uuid.uuid4().hex[:12]}", name=name, arguments={"profile_id": profile_id}
        )
        _, outcome = await self._run(
            request, conversation_id="c_keyboard", profile_id=KEYBOARD, lang=lang, role="parent"
        )
        if outcome.awaiting is None:  # refused, or its decision could not be logged
            return outcome
        _, outcome = await self.confirm(outcome.awaiting.id, lang=lang, given_by=yes_from)
        return outcome

    async def warm_up(self) -> None:
        """Embed every tool now, not during the first turn that needs it. A model that
        cannot load is logged here, and turns fall back to the first tools."""
        if self.chooses:
            try:
                await self._passages(
                    [name for name, tool in self._tools.items() if not tool.manifest.hidden]
                )
            except EngineUnavailableError as exc:
                self._fall_back(f"the embedder failed ({type(exc).__name__})")  # no paths in logs

    async def _nearest(self, request: str, names: list[str], count: int) -> list[str]:
        """The `count` tools of `names` nearest to `request`; by shared words without an
        embedder, or when it fails (review of M2-01: never every turn failing)."""
        if self._embedder is None:
            self._fall_back("no embedder")
            return self._by_words(request, names, count)
        try:
            vectors = await self._passages(names)
            query = (await self._embedder.embed([request], "query"))[0]
        except EngineUnavailableError as exc:
            self._fall_back(f"the embedder failed ({type(exc).__name__})")  # no paths in logs
            return self._by_words(request, names, count)
        scores = np.stack([vectors[n] for n in names]) @ query
        return [names[int(i)] for i in np.argsort(-scores, kind="stable")[:count]]

    def _by_words(self, request: str, names: list[str], count: int) -> list[str]:
        """Without embeddings: the tools whose description and examples share the most
        words with `request`, then those that inform (the time, the weather, the web),
        then load order. Review of M2-05: the first loaded (the lists) used to push the
        weather and the web out."""
        asked = _content_words(request)

        def rank(index_name: tuple[int, str]) -> tuple[int, bool, int]:
            index, name = index_name
            shared = len(asked & _content_words(self.passage(name)))
            return -shared, self._tools[name].manifest.category != "info", index

        return [name for _, name in sorted(enumerate(names), key=rank)[:count]]

    def _fall_back(self, why: str) -> None:
        if not self._warned:
            log.warning("%s: beyond %d tools, the closest by words are offered", why, self._max)
            self._warned = True

    async def _passages(self, names: Sequence[str]) -> dict[str, npt.NDArray[np.float32]]:
        assert self._embedder is not None
        async with self._embedding:
            missing = [n for n in names if n not in self._vectors]
            if missing:
                rows = await self._embedder.embed([self.passage(n) for n in missing], "passage")
                self._vectors.update(zip(missing, rows, strict=True))
        return self._vectors

    def passage(self, model_name: str) -> str:
        """A tool as embedded: its description, then its examples in every language."""
        manifest = self._tools[model_name].manifest
        examples = [text for texts in manifest.examples.values() for text in texts]
        return " ".join([manifest.description, *examples])

    def capabilities(self, profile_id: str | None, lang: str) -> list[str]:
        """What the loaded plugins let Jarvis do for this profile, for the system prompt
        (M1-15): one phrase per plugin with a tool `policy` offers, in load order, whether
        or not a turn offers it (ADR 0017). A plugin without the language speaks English,
        or its first language.
        """
        offered = {spec.name for spec in self.specs(profile_id)}
        found: dict[str, str] = {}
        for tool in self._all():
            plugin = tool.plugin
            if plugin.id not in found and tool.manifest.model_name in offered:
                phrases = plugin.capability
                found[plugin.id] = (
                    phrases.get(lang) or phrases.get("en") or next(iter(phrases.values()))
                )
        return list(found.values())

    def names(self) -> list[str]:
        """Every loaded tool, by its dotted name (the evaluation suite skips the others)."""
        return [tool.manifest.name for tool in self._all()]

    def source(self, model_name: str) -> str:
        """The plugin a tool belongs to: the `source` of its results."""
        found = self._tools.get(model_name)
        return found.plugin.id if found else "unknown"

    def tool(self, model_name: str) -> ToolManifest | None:
        found = self._tools.get(model_name)
        return found.manifest if found else None

    def submit(
        self,
        request: ToolCallRequest,
        *,
        conversation_id: str,
        profile_id: str | None,
        lang: str,
        role: Role | None,
    ) -> tuple[ToolCall, ActionDecision]:
        """The `ToolCall` built from the model's request and `policy`'s decision on it,
        written to the action log. A decision that cannot be written denies the call,
        except Jarvis's own (stop, export: hidden tools); an erasure is denied too."""
        tool = self._tools[request.name]
        call = ToolCall(
            conversation_id=conversation_id,
            profile_id=profile_id,
            role=role,
            tool=tool.manifest.name,
            arguments=request.arguments,
            lang=lang,
        )
        return call, self._decided(call, tool, lang)

    def _decided(
        self, call: ToolCall, tool: _Tool, lang: str, *, yes: str | None = None
    ) -> ActionDecision:
        """`policy`'s decision on `call`, written to the action log; see `submit`. `yes`:
        who said yes, written with the decision's reason (M3-06)."""
        decision = self._policy.decide(call, self._as_decided(tool.manifest))
        if self._log is not None:
            try:
                line = self._log.decided(
                    profile_id=call.profile_id,
                    tool=call.tool,
                    arguments=logged_arguments(tool.manifest, dict(call.arguments)),
                    decision=decision.decision.value,
                    reason=decision.reason if yes is None else f"{decision.reason}; {yes}",
                )
                if decision.decision is Decision.NEEDS_APPROVAL:  # its approval refers to it
                    self._approval_lines[call.id] = line
                    while len(self._approval_lines) > MAX_APPROVING:
                        del self._approval_lines[next(iter(self._approval_lines))]
            except ActionLogError:
                # A resolver is decided as the call it serves: not one of Jarvis's own.
                logged = _logged_first(self._as_decided(tool.manifest))
                if logged and decision.decision is not Decision.DENIED:
                    decision = ActionDecision(
                        call_id=call.id, decision=Decision.DENIED, reason=LOG_UNAVAILABLE, lang=lang
                    )
        return decision

    async def confirm(
        self, call_id: str, *, lang: str, given_by: str | None = None
    ) -> tuple[ToolManifest | None, ToolOutcome]:
        """Run the call `run` held for the person's yes (M3-06), once.

        The interface heard the yes from the requester; it becomes a grant bound to that
        very call (its id, tool, arguments and profile), then `policy` decides again: a
        call that also needs a parent's approval, or whose permission was withdrawn
        meanwhile, does not run. Only a call held here can be confirmed, only once, and
        only for `HOLD_S`. `given_by`: who said yes, for the log (None: the requester, or
        a voice not identified)."""
        self._drop_expired()
        held = self._awaiting.pop(call_id, None)
        if held is not None and time.monotonic() >= held.until:
            held = None
        tool = None if held is None else self._tools.get(held.call.tool.replace(".", "_"))
        late = self._stopped.pop(call_id, None) if held is None else None
        stopped = None if late is None else late.call
        stopped_tool = None if stopped is None else self._tools.get(stopped.tool.replace(".", "_"))
        if stopped is not None and stopped_tool is not None:
            heard = f"yes from {given_by}" if given_by else "yes heard"
            self._refused(stopped, stopped_tool, STOPPED, f"; {heard}")
            return stopped_tool.manifest, _failed(STOPPED, t("confirm.not_done", lang))
        if held is None or tool is None:
            return None, _failed("no call waits for this confirmation", t("tool.failed", lang))
        call = held.call
        if tool.manifest.resolve is not None:
            # The yes was for what was restated: resolved again, it must be the same
            # ("la liste" may name another list now that the first one went).
            again, verdict = await self._resolve(tool.manifest.resolve, call)
            values = None if again is APPROVAL_FIRST else again.data
            if again.status is not ToolStatus.DONE or values != held.values:
                withdrawn = (
                    verdict.decision is Decision.DENIED and verdict.reason != LOG_UNAVAILABLE
                )
                heard = f"yes from {given_by}" if given_by else "yes heard"
                if again.summary == STOPPED_RUNNING:  # cut while it was resolved again
                    self._refused(call, tool, STOPPED, f"; {heard}")
                    return tool.manifest, _failed(STOPPED, t("confirm.not_done", lang))
                if verdict.reason == LOG_UNAVAILABLE:
                    why = "not run: the action log is unavailable"
                elif withdrawn or (again is APPROVAL_FIRST) != (held.values is None):
                    why = "not run: its permission changed since the restatement"
                else:
                    why = "not run: what it acts on changed since the restatement"
                self._refused(call, tool, why, f"; {heard}")
                said = again.speech if again.status is not ToolStatus.DONE else None
                return tool.manifest, _failed(why, said or t("confirm.changed", lang))
        try:
            self._policy.grant(call, "confirmation", given_by=given_by)
        except GrantRefused:  # "stop everything" came while it was resolved again
            heard = f"yes from {given_by}" if given_by else "yes heard"
            self._refused(call, tool, STOPPED, f"; {heard}")
            return tool.manifest, _failed(STOPPED, t("confirm.not_done", lang))
        yes = f"yes from {given_by}" if given_by else "yes heard"
        decision = self._decided(call, tool, lang, yes=yes)
        log.info(
            "tool %s confirmed: %s (%s)",
            call.tool,
            decision.decision,
            decision.reason,
            extra={"tool": call.tool, "call_id": call.id, "decision": decision.decision},
        )
        return tool.manifest, await self._answer(call, decision, lang)

    async def halt(self, *, lang: str, cut_since: float | None = None) -> Halted:
        """ "Stop everything" (M3-07): `policy` revokes every grant; the calls waiting for
        their yes become denied, each logged so; the calls running are cancelled, each
        logged `interrupted` and answered `unverified` (AGENTS rule 8: their effect is
        unknown, never said undone). Returns the tools of each kind.

        Called on the registry's event loop. A tool that calls it is not cut itself.
        `cut_since` (monotonic): the calls a barge-in cancelled since then are reported
        as interrupted too (the wake word of "arrête tout" cut them). `lang`: unused,
        kept for the callers."""
        self._policy.halt()
        self._halts += 1
        self._drop_expired()  # a call whose time is up was not waiting any more
        denied = []
        for call_id, held in list(self._awaiting.items()):
            self._stopped[call_id] = held
            while len(self._stopped) > MAX_AWAITING:
                del self._stopped[next(iter(self._stopped))]
            tool = self._tools.get(held.call.tool.replace(".", "_"))
            if tool is not None:
                self._refused(held.call, tool, STOPPED)
            denied.append(held.call.tool)
        self._awaiting.clear()
        for approval_id, waiting in list(self._approving.items()):
            # Denied: an answer after "stop everything" is refused (M3-08). The halt says
            # what it denied; the parents' messages say it stopped.
            del self._approving[approval_id]
            waiting.timer.cancel()
            tool = self._tools.get(waiting.call.tool.replace(".", "_"))
            with contextlib.suppress(ActionLogError):
                self._record(approval_id, "denied", None)
            if tool is not None:
                self._refused(waiting.call, tool, STOPPED)
            denied.append(waiting.call.tool)
            self._closed(approval_id, ApprovalEnd("stopped"))
        caller = asyncio.current_task()
        # A plugin's ring stop is itself a stop (an earlier "arrête tout"'s, M3-07): spared.
        stops = set(self.stop_tools().values())
        running = []
        for call, task in list(self._running.values()):
            # A handler already returned is done, not cut: it is not cancelled any more.
            # Another halt's (or its own) is spared; one another halt cuts is its to tell.
            spared = call.tool in CONTROL_TOOLS or call.tool in stops
            if spared or task is caller or task in self._halting:
                continue
            if task.cancel():
                self._halting.add(task)
                running.append((call, task))
        if running:
            # Their lines are written as they end; a handler that holds on is not waited.
            await asyncio.wait([task for _, task in running], timeout=HALT_WAIT_S)
        # A handler that caught the cancellation and returned was not cut; a reading
        # for a restatement is no action under way (its call never ran).
        cut = [
            call.tool
            for call, task in running
            if (not task.done() or task.cancelled()) and call.tool not in self._resolvers
        ]
        if cut_since is not None:
            cut += [tool for _, tool, at in self._cut if at >= cut_since]
        self._cut.clear()
        log.info("stop everything: %d denied, %d interrupted", len(denied), len(cut))
        return Halted(denied=denied, interrupted=cut)

    @property
    def halts(self) -> int:
        """How many times everything was stopped since start (M3-07)."""
        return self._halts

    def _refused(self, call: ToolCall, tool: _Tool, reason: str, detail: str = "") -> None:
        """A yes refused by the registry itself, written as a denied decision, so that a
        parent tells it from a "non" (M3-06). `detail` (a plugin's summary, who said yes)
        goes to the action log only: the application log keeps the fixed reason."""
        log.info("tool %s not confirmed: %s", call.tool, reason, extra={"tool": call.tool})
        if self._log is None:
            return
        with contextlib.suppress(ActionLogError):
            self._log.decided(
                profile_id=call.profile_id,
                tool=call.tool,
                arguments=logged_arguments(tool.manifest, dict(call.arguments)),
                decision=Decision.DENIED.value,
                reason=f"{REFUSED}{reason}{detail}",
            )

    def _as_decided(self, tool: ToolManifest) -> ToolManifest:
        """The manifest `policy` decides on. A tool that resolves another's restatement
        (`resolve`, M3-06) is hidden from the model, but reads for the call it serves:
        it is decided as that call is, with the household's cells, not as Jarvis's own
        hidden tools (stop, export, erase), on the table alone."""
        return tool.model_copy(update={"hidden": False}) if tool.name in self._resolvers else tool

    def _child(self, call: ToolCall) -> bool:
        """A child's call (M3-09): `policy`'s role for the profile or the role the voice
        gave, either one, as for the child rule (a parent's profile with a voice taken for
        a child's is filtered). Unreadable roles read as a guest's: not filtered."""
        return call.role == "child" or self._policy.role(call.profile_id, call.role) == "child"

    def _drop_expired(self) -> None:
        """Forget the calls whose time for a yes is up: their arguments are not kept."""
        now = time.monotonic()
        for kept in (self._awaiting, self._stopped):
            for call_id in [key for key, held in kept.items() if held.until <= now]:
                del kept[call_id]

    def speaker_role(self, profile_id: str | None, role: Role | None = None) -> Role:
        """The role `policy` gives a speaker now: the profile's (read live), else `role`,
        else the default role (M3-09: a child's rule goes with their question)."""
        return self._policy.role(profile_id, role)

    def restatement(self, call: ToolCall, lang: str) -> str:
        """What Jarvis says before `call`, an irreversible action, to ask for the yes: the
        manifest's sentence (`confirm`) filled with the call's arguments, or with what its
        `resolve` tool found when it has one, a long one cut with "…"; the general one
        without it, or when a value it needs is missing or not text nor a number (a list
        would be read as Python writes it)."""
        found = self._tools.get(call.tool.replace(".", "_"))
        key = found.manifest.confirm if found is not None else None
        if key is not None:
            source: Mapping[str, Any] = call.arguments
            if found is not None and found.manifest.resolve is not None:
                held = self._awaiting.get(call.id)
                source = held.values if held is not None and held.values is not None else {}
            needed = placeholders(template(key, lang) or "")
            values = {name: source.get(name) for name in needed}
            if all(_sayable(value) for value in values.values()):
                return t(key, lang, **{name: _cut(str(v)) for name, v in values.items()})
        return t("tool.confirm", lang)

    def approval_action(self, call: ToolCall, lang: str) -> str:
        """What a parent's phone shows of `call`, waiting for their approval (M3-08): the
        manifest's sentence (`ask`) filled with the call's arguments, a long one cut with
        "…", a whole number without its decimal; the general one, naming the tool,
        without it, when a value it needs is missing or not text nor a number, or when the
        tool reads its target first (`resolve`: the model's words may not name it)."""
        found = self._tools.get(call.tool.replace(".", "_"))
        key = found.manifest.ask if found is not None else None
        if found is not None and key is not None and found.manifest.resolve is None:
            filled = _filled(key, call.arguments, lang)
            if filled is not None:
                return filled
        return t("approval.action", lang, tool=call.tool)

    async def approval_text(self, request: ApprovalRequest, profile_id: str, lang: str) -> str:
        """What `profile_id`'s phone shows of a call waiting for approval (PR 5b). A tool
        with `resolve` reads its target for that message, decided by `policy` as that
        parent's own read (their profile, their cells: rule 3) and logged so; what it
        found is kept, to be read again at their "Allow"; a parent's other phones show
        what was kept for them, unread. Anything but a read allowed that found something
        sayable, or an approval no longer waiting, gives `approval_action`'s sentence,
        which names the tool. Not to be called twice at once for one parent: the last
        read would be kept, whatever the first phone shows (Telegram reads each once)."""
        call = request.call
        found = self._tools.get(call.tool.replace(".", "_"))
        general = self.approval_action(call, lang)
        if found is None or found.manifest.resolve is None or found.manifest.ask is None:
            return general
        waiting = self._approving.get(request.id)
        if waiting is None:  # answered, expired, or Jarvis stopping
            return general
        if profile_id in waiting.shown:  # one target per parent, whichever phone
            return _filled(found.manifest.ask, waiting.shown[profile_id], lang) or general
        resolved, _ = await self._resolve(found.manifest.resolve, call, reader=profile_id)
        if resolved is APPROVAL_FIRST or resolved.status is not ToolStatus.DONE:
            return general
        text = _filled(found.manifest.ask, resolved.data, lang)
        waiting = self._approving.get(request.id)
        if text is None or waiting is None:
            return general
        waiting.shown[profile_id] = dict(resolved.data)
        return text

    async def execute(self, call: ToolCall, decision: ActionDecision, *, lang: str) -> ToolOutcome:
        """Run `call` if `decision` allows that very call and `policy` still does. The
        grants it rests on (a yes, an approval: M3-06) are used up as it runs, once."""
        tool = self._tools.get(call.tool.replace(".", "_"))
        if tool is None:  # a call `submit` did not build: logged like any attempt
            log.warning(
                "unknown tool %s given to execute", call.tool[:64], extra={"tool": call.tool[:64]}
            )
            self._attempted(call.tool, call.profile_id, UNKNOWN_TOOL)
            return _failed(f"unknown tool {call.tool!r}")
        current = self._policy.decide(call, self._as_decided(tool.manifest))
        if (
            decision.call_id != call.id
            or decision.decision is not Decision.ALLOWED
            or current.decision is not Decision.ALLOWED
        ):
            log.warning(
                "tool %s not run: no allowed decision for call %s",
                call.tool,
                call.id,
                extra={"tool": call.tool, "call_id": call.id, "decision": current.decision},
            )
            refused = _failed("not allowed")
            line = self._started(call, tool.manifest, Decision.DENIED)  # refused here
            self._finished(line, call, tool.manifest, refused)
            return refused
        if current.grant_ids and not self._policy.usable(current.grant_ids):
            # The yes (or the approval) was used by another run, or expired meanwhile.
            refused = _failed("its confirmation was used or expired")
            line = self._started(call, tool.manifest, Decision.DENIED)  # refused here
            self._finished(line, call, tool.manifest, refused)
            return refused
        line = self._started(call, tool.manifest, current.decision)
        logged = _logged_first(self._as_decided(tool.manifest))
        if line is None and self._log is not None and logged:
            return _failed(LOG_UNAVAILABLE, t("tool.failed", lang))  # not run: yes kept
        # Nothing awaited since `usable`: the grants are still there, used up now, once.
        if current.grant_ids and not self._policy.use(current.grant_ids):
            refused = _failed("its confirmation was used or expired")
            self._finished(line, call, tool.manifest, refused)
            return refused
        context = ToolContext(
            call.id,
            call.conversation_id,
            call.profile_id,
            lang,
            safe_search="strict" if tool.plugin.safe_search and self._child(call) else None,
        )
        started = time.perf_counter()
        handler: asyncio.Task[ToolOutcome] | None = None
        try:
            # Its own task, which "stop everything" cancels without cancelling the turn.
            handler = asyncio.ensure_future(tool.handler(dict(call.arguments), context))
            self._running[call.id] = (call, handler)
            outcome = await handler
        except asyncio.CancelledError:
            turn = asyncio.current_task()
            if handler in self._halting and not (turn is not None and turn.cancelling()):
                # "Stop everything": the turn goes on and says the effect is unknown.
                outcome = ToolOutcome(
                    ToolStatus.UNVERIFIED, STOPPED_RUNNING, speech=t("tool.interrupted", lang)
                )
                self._finished(line, call, tool.manifest, outcome, status=INTERRUPTED)
                return outcome
            # A barge-in, a key press, or Jarvis stopping: the tool may have acted.
            stops = set(self.stop_tools().values())
            if handler not in self._halting and call.tool not in (
                self._resolvers | CONTROL_TOOLS | stops
            ):
                # A reading, a halt, or a ring stop (itself a stop, M3-07) is no action
                # under way; a call a halt cut is that halt's to tell.
                cut = (call.id, call.tool, time.monotonic())
                self._cut = [*self._cut[-(MAX_AWAITING - 1) :], cut]
            cancelled = ToolOutcome(ToolStatus.UNVERIFIED, "cancelled: its effect is unknown")
            self._finished(line, call, tool.manifest, cancelled, status=INTERRUPTED)
            raise
        except ValidationError as exc:
            outcome = _failed(f"invalid arguments: {_fields(exc)}")
        except Exception as exc:
            log.exception("tool %s crashed (%s)", call.tool, type(exc).__name__)
            outcome = _failed(f"{type(exc).__name__}")
        finally:
            self._running.pop(call.id, None)
            if handler is not None:
                self._halting.discard(handler)
        elapsed_ms = (time.perf_counter() - started) * 1000
        log.info(
            "tool %s: %s in %.0f ms",
            call.tool,
            outcome.status,
            elapsed_ms,
            extra={
                "tool": call.tool,
                "call_id": call.id,
                "status": outcome.status,
                "tool_ms": round(elapsed_ms, 1),
            },
        )
        self._finished(line, call, tool.manifest, outcome)
        return outcome

    def _started(self, call: ToolCall, tool: ToolManifest, decision: Decision) -> str | None:
        """The execution's line, written `running`; None without a log, or if it
        cannot be written."""
        if self._log is None:
            return None
        try:
            return self._log.started(
                profile_id=call.profile_id,
                tool=call.tool,
                arguments=logged_arguments(tool, dict(call.arguments)),
                decision=decision.value,
            )
        except ActionLogError:
            return None

    def _finished(
        self,
        line: str | None,
        call: ToolCall,
        tool: ToolManifest,
        outcome: ToolOutcome,
        *,
        status: str | None = None,
    ) -> None:
        if self._log is None or line is None:
            return
        # A fact's id is known once the plugin stored it: its line carries the id only.
        ids = (
            logged_arguments(tool, dict(call.arguments), outcome.data)
            if tool.category in IDS_ONLY
            else None
        )
        # A line not finished is warned by the log, and reads `interrupted` at next start.
        with contextlib.suppress(ActionLogError):
            self._log.finished(
                line,
                status=status or outcome.status.value,
                summary=outcome.summary,
                arguments=ids,
            )

    async def run(
        self,
        request: ToolCallRequest,
        *,
        conversation_id: str,
        profile_id: str | None,
        lang: str,
        role: Role | None,
    ) -> tuple[ToolManifest | None, ToolOutcome]:
        """Submit the model's request to `policy`, then execute it if allowed. A hidden
        tool is not the model's to call: it is unknown to it."""
        found = self._tools.get(request.name)
        if found is not None and found.manifest.hidden:
            log.warning("the model called a hidden tool", extra={"tool": request.name[:64]})
            self._attempted(found.manifest.name, profile_id, HIDDEN_TOOL)
            return None, _failed(f"unknown tool {request.name!r}")
        return await self._run(
            request,
            conversation_id=conversation_id,
            profile_id=profile_id,
            lang=lang,
            role=role,
        )

    async def _run(
        self,
        request: ToolCallRequest,
        *,
        conversation_id: str,
        profile_id: str | None,
        lang: str,
        role: Role | None,
    ) -> tuple[ToolManifest | None, ToolOutcome]:
        tool = self._tools.get(request.name)
        if tool is None:
            log.warning("the model called an unknown tool", extra={"tool": request.name[:64]})
            self._attempted(request.name, profile_id, UNKNOWN_TOOL)
            return None, _failed(f"unknown tool {request.name!r}")
        if request.invalid_arguments is not None:
            self._attempted(tool.manifest.name, profile_id, NOT_AN_OBJECT)
            return tool.manifest, _failed("the arguments are not a JSON object")
        call, decision = self.submit(
            request,
            conversation_id=conversation_id,
            profile_id=profile_id,
            lang=lang,
            role=role,
        )
        log.info(
            "tool %s: %s (%s)",
            call.tool,
            decision.decision,
            decision.reason,
            extra={"tool": call.tool, "call_id": call.id, "decision": decision.decision},
        )
        halts = self._halts
        outcome = await self._answer(call, decision, lang)
        values: Mapping[str, Any] | None = None
        if outcome.awaiting is not None and tool.manifest.resolve is not None:
            resolved, _ = await self._resolve(tool.manifest.resolve, call)
            if resolved.summary == STOPPED_RUNNING:
                # Its reading was cut: the call itself never ran. The summary stays, so
                # that the turn stops its round; the sentence says nothing was done.
                resolved = replace(
                    resolved, status=ToolStatus.FAILED, speech=t("confirm.not_done", lang)
                )
            if resolved.status is not ToolStatus.DONE:
                # Nothing to act on ("no such list"): said at once, nothing waits, and
                # the log line of its "needs_confirmation" is closed.
                self._refused(call, tool, "not held", f": {resolved.summary}")
                return tool.manifest, resolved
            values = None if resolved is APPROVAL_FIRST else resolved.data
        if outcome.awaiting is not None and self._halts != halts:
            # Everything stopped while it was read: never held, nor restated after.
            self._refused(call, tool, STOPPED)
            return tool.manifest, _failed(STOPPED, t("confirm.not_done", lang))
        if outcome.awaiting is not None:
            self._drop_expired()
            hold = HOLD_S if HOLD_S is not None else self._policy.grant_ttl_s
            self._awaiting[call.id] = _Held(call, time.monotonic() + hold, values)
            while len(self._awaiting) > MAX_AWAITING:
                del self._awaiting[next(iter(self._awaiting))]
        return tool.manifest, outcome

    async def _resolve(
        self, name: str, call: ToolCall, *, reader: str | None = None
    ) -> tuple[ToolOutcome, ActionDecision]:
        """What the plugin finds the waiting call would act on, through `policy` like any
        call: its hidden tool `name`, given the same arguments (M3-06). It reads for the
        call it serves, so it is decided as that call is, with the household's cells: a
        guest given the lists by a parent may clear one. A cell that asks a parent's
        approval resolves nothing (the general sentence), so that the approval is asked
        for the call itself, after its yes. Anything else but `done` is a failure:
        nothing waits, and nothing ran. With `policy`'s decision on the reading, which
        tells a permission withdrawn from a list gone. `reader`: a parent whose message
        shows the target (PR 5b): decided and logged as that parent's read instead."""
        resolver = self._tools[name.replace(".", "_")]
        reading = ToolCall(
            conversation_id=call.conversation_id,
            profile_id=call.profile_id if reader is None else reader,
            role=call.role if reader is None else None,
            tool=resolver.manifest.name,
            arguments=dict(call.arguments),
            lang=call.lang,
        )
        decision = self._decided(reading, resolver, call.lang)
        if decision.decision is Decision.NEEDS_APPROVAL:
            self._approval_lines.pop(reading.id, None)  # a reading is never asked
            return APPROVAL_FIRST, decision
        outcome = await self._answer(reading, decision, call.lang)
        if outcome.status is ToolStatus.DONE and outcome.data:
            return outcome, decision
        if outcome.status is ToolStatus.DONE:  # found nothing to say: nothing to confirm
            return _failed("resolved nothing", t("tool.failed", call.lang)), decision
        return replace(outcome, status=ToolStatus.FAILED, denied=False), decision

    async def _answer(self, call: ToolCall, decision: ActionDecision, lang: str) -> ToolOutcome:
        """The outcome of `call` given `decision`: run when allowed, else why not."""
        if decision.decision is Decision.DENIED and decision.reason == LOG_UNAVAILABLE:
            # Not `policy`'s refusal: no "qui me parle ?", which would fail the same way.
            return _failed(LOG_UNAVAILABLE, t("tool.failed", lang))
        if decision.decision is Decision.DENIED:
            return replace(_failed(decision.reason, t("tool.denied", lang)), denied=True)
        if decision.decision is Decision.NEEDS_CONFIRMATION:
            # Said as is without a way to answer; else the turn restates the call (M3-06).
            waits = _failed(decision.reason, t("tool.needs_confirmation", lang))
            return replace(waits, awaiting=call)
        if decision.decision is Decision.NEEDS_APPROVAL:
            return self._ask_approval(call, decision, lang)
        return await self.execute(call, decision, lang=lang)

    def _ask_approval(self, call: ToolCall, decision: ActionDecision, lang: str) -> ToolOutcome:
        """Hold `call` for a parent's approval (M3-08): recorded `pending`, asked of the
        parents' phones, for `approval_s`. A read is never approved (Ben's decision):
        denied, said plainly. Without phones, or no parent to reach, nothing waits."""
        line = self._approval_lines.pop(call.id, None)
        found = self._tools.get(call.tool.replace(".", "_"))
        if found is None:
            return _failed(decision.reason, t("tool.needs_approval", lang))
        if found.manifest.side_effect == "none":
            self._refused(call, found, "a read is never approved")
            return _failed(decision.reason, t("approval.no_reads", lang))
        approver = self.approver
        if approver is None or self._closing:
            return _failed(decision.reason, t("tool.needs_approval", lang))
        if not approver.reachable():
            self._refused(call, found, "no parent can be asked")
            return _failed(decision.reason, t("approval.nobody", lang))
        if self._log is None:
            approval_id = f"apv_{uuid.uuid4().hex}"
        else:
            try:
                if line is None:
                    raise ActionLogError("the decision that asks for it has no line")
                approval_id = self._log.asked(line, requested_by=call.profile_id)
            except ActionLogError:
                return _failed(LOG_UNAVAILABLE, t("tool.failed", lang))  # never asked
        # A yes already given lasts as long as the approval waits (spec section 7).
        self._policy.renew(call, "confirmation", ttl_s=self._approval_s + self._policy.grant_ttl_s)
        timer = asyncio.get_running_loop().call_later(self._approval_s, self._expired, approval_id)
        self._approving[approval_id] = _Approval(call, timer)
        while len(self._approving) > MAX_APPROVING:
            self._expired(next(iter(self._approving)), "too many approvals waited")
        log.info(
            "tool %s: a parent's approval asked",
            call.tool,
            extra={"tool": call.tool, "call_id": call.id},
        )
        self._notify(approver.ask(ApprovalRequest(approval_id, call)))
        return _failed(APPROVAL_ASKED, t("approval.asked", lang))

    async def answer_approval(
        self, approval_id: str, *, profile_id: str | None, allow: bool
    ) -> Answered:
        """A parent's answer from the phone (M3-08), checked as it arrives: the approval
        still waits (not answered, expired, stopped, nor from before a restart), and the
        account is a parent's at this moment (`policy`'s live roles). The first valid
        answer decides. "Allow" becomes `policy`'s grant for that very call, which is
        decided again and run once, in a task of the registry's own: the caller (the
        phones' channel) is not held, and its cancellation cuts nothing. The result goes
        to the requester, and the phones are told how it ended."""
        waiting = self._approving.get(approval_id)
        if waiting is None or self._closing:
            return Answered(False, "no approval waits under this id")
        call = waiting.call
        tool = self._tools.get(call.tool.replace(".", "_"))
        if tool is None:  # tools are fixed at start: never, but never run blind
            return Answered(False, "unknown tool")
        if profile_id is None or self._policy.role(profile_id) != "parent":
            log.info("tool %s: an approval answer from no parent, ignored", call.tool)
            self._attempted(call.tool, profile_id, NO_PARENT)
            return Answered(False, "not a parent")
        del self._approving[approval_id]
        waiting.timer.cancel()
        shown = waiting.shown.get(profile_id)
        if not allow:
            with contextlib.suppress(ActionLogError):
                self._record(approval_id, "denied", profile_id)
            self._refused(call, tool, "denied by a parent", f"; by {profile_id}")
            outcome = _failed("denied by a parent", t("approval.denied", call.lang))
            self._closed(approval_id, ApprovalEnd("denied", profile_id), call, outcome)
            return Answered(True, "denied")
        task = asyncio.ensure_future(self._run_approved(approval_id, call, tool, profile_id, shown))
        self._approved.add(task)
        task.add_done_callback(self._ran_approved)
        return Answered(True, "allowed")

    def _ran_approved(self, task: asyncio.Task[None]) -> None:
        self._approved.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            log.warning("approvals: an approved call failed (%s)", type(exc).__name__)

    async def _run_approved(
        self,
        approval_id: str,
        call: ToolCall,
        tool: _Tool,
        parent: str,
        shown: Mapping[str, Any] | None = None,
    ) -> None:
        """Run a call a parent allowed: recorded first (the record decides, ADR 0021),
        then `policy`'s grant, decided again, and run once. Each way it ends is told as
        it is: never "allowed" to the phones when nothing could run. `shown`: the target
        that parent's message showed (PR 5b), read again as theirs: changed, nothing
        runs."""
        lang = call.lang
        try:
            # The grant first: "stop everything" since the press refuses it, recorded so.
            self._policy.grant(call, "approval", given_by=parent)
        except GrantRefused:
            with contextlib.suppress(ActionLogError):
                self._record(approval_id, "denied", None)
            self._refused(call, tool, STOPPED, f"; approved by {parent}")
            outcome = _failed(STOPPED, t("confirm.not_done", lang))
            self._closed(approval_id, ApprovalEnd("stopped", parent), call, outcome)
            return
        try:
            # Run only once written, and only if this answer came first there too: a row
            # gone (an erasure), or expired by another start, refuses it. Its grant stays
            # unused, bound to a call no one holds any more.
            if not self._record(approval_id, "allowed", parent):
                raise ActionLogError("the approval no longer waits in the database")
        except ActionLogError:
            self._refused(call, tool, "not run: its approval could not be recorded")
            outcome = _failed(LOG_UNAVAILABLE, t("tool.failed", lang))
            self._closed(approval_id, ApprovalEnd("failed", parent), call, outcome)
            return
        if shown is not None and tool.manifest.resolve is not None:
            approved, halts = f"; approved by {parent}", self._halts
            try:
                again, verdict = await self._resolve(tool.manifest.resolve, call, reader=parent)
            except asyncio.CancelledError:  # Jarvis stopping while it was read: not run
                why = "not run: cut while its target was read again"
                self._refused(call, tool, why, approved)
                outcome = _failed(why, t("tool.failed", lang))
                self._closed(approval_id, ApprovalEnd("failed", parent), call, outcome)
                raise
            except Exception as exc:  # never left open: the phones and the requester told
                log.warning("approvals: a target could not be read again (%s)", type(exc).__name__)
                why = "not run: its target could not be read again"
                self._refused(call, tool, why, approved)
                outcome = _failed(why, t("tool.failed", lang))
                self._closed(approval_id, ApprovalEnd("failed", parent), call, outcome)
                return
            # "Stop everything" while it was read, or after, before this went on.
            if again.summary == STOPPED_RUNNING or self._halts != halts:
                self._refused(call, tool, STOPPED, approved)
                outcome = _failed(STOPPED, t("confirm.not_done", lang))
                self._closed(approval_id, ApprovalEnd("stopped", parent), call, outcome)
                return
            if again is APPROVAL_FIRST or again.status is not ToolStatus.DONE:
                if verdict.reason == LOG_UNAVAILABLE:
                    why = "not run: the action log is unavailable"
                elif again is APPROVAL_FIRST or verdict.decision is Decision.DENIED:
                    why = "not run: the parent's read of its target is no longer allowed"
                else:
                    why = "not run: its target could not be read again"
                self._refused(call, tool, why, approved)
                outcome = _failed(why, t("tool.failed", lang))
                self._closed(approval_id, ApprovalEnd("failed", parent), call, outcome)
                return
            if dict(again.data) != dict(shown):
                why = "not run: what it acts on changed since the parent's message"
                self._refused(call, tool, why, approved)
                outcome = _failed(why, t("confirm.changed", lang))
                self._closed(approval_id, ApprovalEnd("changed", parent), call, outcome)
                return
        outcome = _failed("not run", t("tool.failed", lang))
        try:
            decision = self._decided(call, tool, lang, yes=f"approved by {parent}")
            self._approval_lines.pop(call.id, None)
            if decision.decision in (Decision.ALLOWED, Decision.DENIED):
                outcome = await self._answer(call, decision, lang)
            else:  # a yes gone, or asked again: never restated nor asked twice
                self._refused(call, tool, f"not run: {decision.decision.value} after approval")
                outcome = _failed(decision.reason, t("tool.failed", lang))
        except asyncio.CancelledError:  # Jarvis stopping: it may have acted (rule 8)
            outcome = ToolOutcome(
                ToolStatus.UNVERIFIED,
                "cancelled: its effect is unknown",
                speech=t("tool.interrupted", lang),
            )
            raise
        finally:  # told even when Jarvis stops while it runs
            end = ApprovalEnd("allowed", parent, outcome.status)
            self._closed(approval_id, end, call, outcome)

    def _expired(self, approval_id: str, why: str = "no parent answered in time") -> None:
        """No parent answered in time, or too many wait: denied, and said so."""
        waiting = self._approving.pop(approval_id, None)
        if waiting is None:
            return
        waiting.timer.cancel()
        call = waiting.call
        with contextlib.suppress(ActionLogError):
            self._record(approval_id, "expired", None)
        tool = self._tools.get(call.tool.replace(".", "_"))
        if tool is not None:
            self._refused(call, tool, why)
        outcome = _failed(why, t("approval.expired", call.lang))
        self._closed(approval_id, ApprovalEnd("expired"), call, outcome)

    def _record(self, approval_id: str, status: str, by: str | None) -> bool:
        """How the approval ended, in the database: True if this answer decided there
        (always, without an action log)."""
        if self._log is None:
            return True
        return self._log.answered(approval_id, status=status, answered_by=by)

    def _closed(
        self,
        approval_id: str,
        end: ApprovalEnd,
        call: ToolCall | None = None,
        outcome: ToolOutcome | None = None,
    ) -> None:
        """Tell the parents' phones how it ended, and the requester its result."""
        if self.approver is not None:
            self._notify(self.approver.closed(approval_id, end))
        told = self.on_approval_result
        if told is not None and call is not None and outcome is not None:
            self._notify(told(ApprovalResult(approval_id, call, outcome, end.status)))

    def _notify(self, telling: Coroutine[Any, Any, None]) -> None:
        """Run a notification in its own task: a slow phone never holds a call."""
        task = asyncio.ensure_future(telling)
        self._notifying.add(task)
        task.add_done_callback(self._notified)

    def _notified(self, task: asyncio.Task[Any]) -> None:
        self._notifying.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            log.warning("approvals: a notification failed (%s)", type(exc).__name__)

    def _attempted(self, tool: str, profile_id: str | None, reason: str) -> None:
        """A call that never reached `policy` (one the model attempted, or a `ToolCall`
        for a tool not loaded, handed to `execute`): logged denied, without its arguments
        (they are not a tool's)."""
        if self._log is None:
            return
        with contextlib.suppress(ActionLogError):
            self._log.decided(
                profile_id=profile_id,
                tool=tool[:64],
                arguments={},
                decision=Decision.DENIED.value,
                reason=reason,
            )

    def _all(self) -> list[_Tool]:
        return list(self._tools.values())


class _Publisher:
    """An in-process plugin's `publish`: its events go to the registry's `on_event`."""

    def __init__(self, sinks: list[ToolRegistry], plugin_id: str) -> None:
        self._sinks = sinks
        self._plugin_id = plugin_id

    async def __call__(self, event: PluginEvent) -> None:
        for registry in self._sinks:
            if registry.on_event is not None:
                await registry.on_event(self._plugin_id, event)


# A resolution left to the general sentence: the cell asks a parent's approval (M3-06).
# Told by identity, so that no plugin can return it.
APPROVAL_FIRST = ToolOutcome(ToolStatus.DONE, "not resolved: a parent's approval")


@dataclass(frozen=True)
class Halted:
    """What "stop everything" ended (M3-07): the tools whose call waited for its yes,
    now denied, and those cancelled while they ran, their effect unknown."""

    denied: list[str]
    interrupted: list[str]


@dataclass(frozen=True)
class _Approval:
    """A call that waits for a parent's approval, and the timer that expires it.
    `shown`: what each parent's message showed of its target (PR 5b), by profile id."""

    call: ToolCall
    timer: asyncio.TimerHandle
    shown: dict[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class _Held:
    """A call that waits for its yes, until `until` (monotonic); `values`: what its
    `resolve` tool found, for the restatement."""

    call: ToolCall
    until: float
    values: Mapping[str, Any] | None = None


def _logged_first(tool: ToolManifest) -> bool:
    """Whether the tool runs only once its line is in the action log: every tool but
    Jarvis's own (stop, export: hidden), which must run anyway. An erasure, hidden but
    irreversible, waits for the log: the command is run again (M3-06); so does lifting
    the pause, a parent's act (M3-07)."""
    return not tool.hidden or tool.side_effect == "irreversible" or tool.category == "resume"


def _filled(key: str, values: Mapping[str, Any], lang: str) -> str | None:
    """The locale sentence `key` filled with `values` (a long one cut, a whole number
    without its decimal), or None when a value it needs is missing or unsayable."""
    needed = placeholders(template(key, lang) or "")
    found = {name: values.get(name) for name in needed}
    if not all(_sayable(value) for value in found.values()):
        return None
    return t(key, lang, **{name: _cut(_shown(value)) for name, value in found.items()})


def _sayable(value: object) -> bool:
    """Whether an argument can be restated as it is: text, or a number."""
    return isinstance(value, str | int | float) and not isinstance(value, bool)


def _shown(value: object) -> str:
    """An argument as a parent reads it: 10.0 minutes reads "10"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _cut(text: str) -> str:
    return text if len(text) <= RESTATED_CHARS else f"{text[:RESTATED_CHARS].rstrip()}…"


def _failed(summary: str, speech: str | None = None) -> ToolOutcome:
    return ToolOutcome(ToolStatus.FAILED, summary, speech=speech)


def _fields(exc: ValidationError) -> str:
    return ", ".join(".".join(str(p) for p in error["loc"]) or "?" for error in exc.errors())


def _content_words(text: str) -> set[str]:
    """The words of three letters or more, casefolded. Short function words ("les",
    "the") still count, but every tool shares them alike."""
    return {word for word in re.findall(r"[^\W\d_]{3,}", text.casefold())}
