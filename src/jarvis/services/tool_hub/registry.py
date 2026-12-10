"""The tool registry of the prototype: `tool-hub` in the Jarvis process (ticket P-05).

It loads the plugins of `plugins/*/manifest.yaml`, offers the model the tools `policy`
allows for the profile (at most 8, the nearest to the request: M2-01), and runs a call
only with an `allowed` decision for that very call, checked again at execution (AGENTS
rule 3). Every outcome uses the
normalised envelope. Logs hold ids, tool names, decisions and statuses: never the
arguments, which may be personal (a search, a timer label).
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydantic import ValidationError

from jarvis.services.policy.policy import Policy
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
    PluginServices,
    ToolContext,
    ToolOutcome,
)
from jarvis.shared.engines import Embedder, ToolCallRequest, ToolSpec
from jarvis.shared.events import ActionDecision, Decision, ToolCall, ToolStatus
from jarvis.shared.i18n import mentions, t

log = logging.getLogger(__name__)

MAX_TOOLS = 8  # small local models make far fewer mistakes with a short list (spec, 10)


@dataclass(frozen=True, slots=True)
class _Tool:
    manifest: ToolManifest
    plugin: PluginManifest
    handler: Handler


class ToolRegistry:
    def __init__(
        self,
        policy: Policy,
        plugins: Sequence[tuple[PluginManifest, Mapping[str, Handler]]],
        *,
        embedder: Embedder | None = None,
        max_per_turn: int = MAX_TOOLS,
    ) -> None:
        self._policy = policy
        self._embedder = embedder
        self._max = max_per_turn
        self._vectors: dict[str, npt.NDArray[np.float32]] = {}  # per tool, once
        self._embedding = asyncio.Lock()
        self._warned = False
        self._tools: dict[str, _Tool] = {}
        for plugin, handlers in plugins:
            names = {tool.name for tool in plugin.tools}
            missing, extra = names - handlers.keys(), handlers.keys() - names
            if missing or extra:
                raise ManifestError(
                    f"plugin {plugin.id}: tools without a handler {sorted(missing)}, "
                    f"handlers without a tool {sorted(extra)}"
                )
            for tool in plugin.tools:
                self._tools[tool.model_name] = _Tool(tool, plugin, handlers[tool.name])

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
    ) -> ToolRegistry:
        """The plugins of `directory`, except the ids in `without`."""
        manifests = load_manifests(directory)
        unknown = set(without) - {manifest.id for manifest in manifests}
        if unknown:
            raise ManifestError(f"no plugin {sorted(unknown)} in {directory}")
        plugins = []
        for manifest in manifests:
            if manifest.id in without:
                log.info("plugin %s left out", manifest.id)
                continue
            if manifest.transport != "in-process":
                log.info("plugin %s skipped: stdio plugins come with M2", manifest.id)
                continue
            assert manifest.entry is not None  # checked by the manifest
            module_name, _, function = manifest.entry.partition(":")
            factory: Factory = getattr(importlib.import_module(module_name), function)
            plugins.append((manifest, factory(services)))
        registry = cls(policy or Policy(), plugins, embedder=embedder, max_per_turn=max_per_turn)
        log.info("tools ready: %s", ", ".join(tool.manifest.name for tool in registry._all()))
        return registry

    def specs(
        self, profile_id: str | None, request: str | None = None, lang: str = "fr"
    ) -> list[ToolSpec]:
        """Every tool `policy` allows for this profile, in load order: what Jarvis can do.

        With `request`, a tool with `offered_when` is kept only if the request holds one
        of its phrases: the model cannot call it on its own initiative. What one turn
        offers the model is `offered`, at most `max_per_turn` of these.
        """
        allowed = [
            ToolSpec(tool.manifest.model_name, tool.manifest.description, tool.manifest.parameters)
            for tool in self._all()
            if self._policy.allows(tool.manifest, profile_id)
            and (
                request is None
                or tool.manifest.offered_when is None
                or mentions(request, tool.manifest.offered_when, lang)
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
        if self._embedder is None:
            if not self._warned:
                log.warning(
                    "%d tools and no embedder: the first %d are offered", len(names), self._max
                )
                self._warned = True
            chosen += rest[: self._max - len(chosen)]
        else:
            vectors = await self._passages(rest)
            query = (await self._embedder.embed([request], "query"))[0]
            scores = np.stack([vectors[n] for n in rest]) @ query
            nearest = np.argsort(-scores, kind="stable")[: self._max - len(chosen)]
            chosen += [rest[int(i)] for i in nearest]
        kept = set(chosen)
        return [spec for spec in allowed if spec.name in kept]

    async def warm_up(self) -> None:
        """Embed every tool now, not during the first turn that needs it."""
        if self._embedder is not None and len(self._tools) > self._max:
            await self._passages(list(self._tools))

    async def _passages(self, names: Sequence[str]) -> dict[str, npt.NDArray[np.float32]]:
        assert self._embedder is not None
        async with self._embedding:
            missing = [n for n in names if n not in self._vectors]
            if missing:
                rows = await self._embedder.embed([self._passage(n) for n in missing], "passage")
                self._vectors.update(zip(missing, rows, strict=True))
        return self._vectors

    def _passage(self, model_name: str) -> str:
        """A tool as embedded: its description, then its examples in every language."""
        manifest = self._tools[model_name].manifest
        examples = [text for texts in manifest.examples.values() for text in texts]
        return " ".join([manifest.description, *examples])

    def capabilities(self, profile_id: str | None, lang: str) -> list[str]:
        """What the loaded plugins let Jarvis do for this profile, for the system prompt
        (M1-15): one phrase per plugin with a tool `policy` allows, in load order, whether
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
    ) -> tuple[ToolCall, ActionDecision]:
        """The `ToolCall` built from the model's request and `policy`'s decision on it."""
        tool = self._tools[request.name]
        call = ToolCall(
            conversation_id=conversation_id,
            profile_id=profile_id,
            tool=tool.manifest.name,
            arguments=request.arguments,
            lang=lang,
        )
        return call, self._policy.decide(call, tool.manifest)

    async def execute(self, call: ToolCall, decision: ActionDecision, *, lang: str) -> ToolOutcome:
        """Run `call` if `decision` allows that very call and `policy` still does."""
        tool = self._tools.get(call.tool.replace(".", "_"))
        if tool is None:
            return _failed(f"unknown tool {call.tool!r}")
        current = self._policy.decide(call, tool.manifest)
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
            return _failed("not allowed")
        context = ToolContext(call.id, call.conversation_id, call.profile_id, lang)
        started = time.perf_counter()
        try:
            outcome = await tool.handler(dict(call.arguments), context)
        except ValidationError as exc:
            outcome = _failed(f"invalid arguments: {_fields(exc)}")
        except Exception as exc:
            log.exception("tool %s crashed (%s)", call.tool, type(exc).__name__)
            outcome = _failed(f"{type(exc).__name__}")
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
        return outcome

    async def run(
        self,
        request: ToolCallRequest,
        *,
        conversation_id: str,
        profile_id: str | None,
        lang: str,
    ) -> tuple[ToolManifest | None, ToolOutcome]:
        """Submit the model's request to `policy`, then execute it if allowed."""
        tool = self._tools.get(request.name)
        if tool is None:
            log.warning("the model called an unknown tool", extra={"tool": request.name[:64]})
            return None, _failed(f"unknown tool {request.name!r}")
        if request.invalid_arguments is not None:
            return tool.manifest, _failed("the arguments are not a JSON object")
        call, decision = self.submit(
            request, conversation_id=conversation_id, profile_id=profile_id, lang=lang
        )
        log.info(
            "tool %s: %s (%s)",
            call.tool,
            decision.decision,
            decision.reason,
            extra={"tool": call.tool, "call_id": call.id, "decision": decision.decision},
        )
        if decision.decision is Decision.DENIED:
            return tool.manifest, _failed(decision.reason, t("tool.denied", lang))
        if decision.decision is Decision.NEEDS_APPROVAL:
            return tool.manifest, _failed(decision.reason, t("tool.needs_approval", lang))
        return tool.manifest, await self.execute(call, decision, lang=lang)

    def _all(self) -> list[_Tool]:
        return list(self._tools.values())


def _failed(summary: str, speech: str | None = None) -> ToolOutcome:
    return ToolOutcome(ToolStatus.FAILED, summary, speech=speech)


def _fields(exc: ValidationError) -> str:
    return ", ".join(".".join(str(p) for p in error["loc"]) or "?" for error in exc.errors())
