"""The tool registry of the prototype: `tool-hub` in the Jarvis process (ticket P-05).

It loads the plugins of `plugins/*/manifest.yaml`, offers the model the tools `policy`
allows for the profile (at most 8), and runs a call only with an `allowed` decision for
that very call, checked again at execution (AGENTS rule 3). Every outcome uses the
normalised envelope. Logs hold ids, tool names, decisions and statuses: never the
arguments, which may be personal (a search, a timer label).
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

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
from jarvis.shared.engines import ToolCallRequest, ToolSpec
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
        self, policy: Policy, plugins: Sequence[tuple[PluginManifest, Mapping[str, Handler]]]
    ) -> None:
        self._policy = policy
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
        registry = cls(policy or Policy(), plugins)
        log.info("tools ready: %s", ", ".join(tool.manifest.name for tool in registry._all()))
        if len(registry._all()) > MAX_TOOLS:
            log.warning(
                "more than %d tools: the last ones are neither offered nor named in the "
                "prompt until selection by similarity (M2)",
                MAX_TOOLS,
            )
        return registry

    def specs(
        self, profile_id: str | None, request: str | None = None, lang: str = "fr"
    ) -> list[ToolSpec]:
        """The tools offered to the model for this profile (selection by similarity: M2).

        With `request`, a tool with `offered_when` is offered only if the request holds
        one of its phrases: the model cannot call it on its own initiative.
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
        return allowed[:MAX_TOOLS]

    def capabilities(self, profile_id: str | None, lang: str) -> list[str]:
        """What the loaded plugins let Jarvis do for this profile, for the system prompt
        (M1-15): one phrase per plugin with a tool offered to the model (`policy`
        allows it, within `MAX_TOOLS`), in load order. A plugin without the language
        speaks English, or its first language.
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
