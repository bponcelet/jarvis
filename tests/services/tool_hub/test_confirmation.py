"""An irreversible call runs only on a yes bound to it, used once (ticket M3-06)."""

from __future__ import annotations

from typing import Any

from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import Decision, ToolStatus
from jarvis.shared.i18n import t

MANIFEST = {
    "id": "pantry", "version": "0.1.0", "scope": "household", "transport": "in-process",
    "entry": "x:y", "capability": {"fr": "gérer le garde-manger", "en": "run the pantry"},
    "tools": [{"name": "pantry.clear", "description": "Empty a list.", "category": "lists",
               "side_effect": "irreversible",
               "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                              "required": ["list"]}}],
}  # fmt: skip


def pantry() -> tuple[ToolRegistry, Policy, list[dict[str, Any]]]:
    cleared: list[dict[str, Any]] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        cleared.append(arguments)
        return ToolOutcome(ToolStatus.DONE, "list cleared")

    policy = Policy()
    manifest = PluginManifest.model_validate(MANIFEST)
    return ToolRegistry(policy, [(manifest, {"pantry.clear": clear})]), policy, cleared


def request(name: str = "courses") -> ToolCallRequest:
    return ToolCallRequest(id="c1", name="pantry_clear", arguments={"list": name})


async def test_nothing_irreversible_runs_before_the_yes() -> None:
    tools, _, cleared = pantry()
    _, outcome = await tools.run(
        request(), conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert outcome.status is ToolStatus.FAILED and cleared == []
    assert outcome.speech == t("tool.needs_confirmation", "fr") and not outcome.denied


async def test_a_yes_runs_that_call_once() -> None:
    tools, policy, cleared = pantry()
    call, decision = tools.submit(
        request(), conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert decision.decision is Decision.NEEDS_CONFIRMATION
    policy.grant(call, "confirmation")  # the interface heard the yes
    allowed = policy.decide(call, tools.tool("pantry_clear"))  # type: ignore[arg-type]
    assert (await tools.execute(call, allowed, lang="fr")).status is ToolStatus.DONE
    again = await tools.execute(call, allowed, lang="fr")  # the grant is used up
    assert again.status is ToolStatus.FAILED and cleared == [{"list": "courses"}]


async def test_the_model_cannot_ride_a_yes_with_another_call() -> None:
    tools, policy, cleared = pantry()
    call, _ = tools.submit(request(), conversation_id="c", profile_id=None, lang="fr", role=None)
    policy.grant(call, "confirmation")
    # After the yes, the model issues another call: another list, or the same one anew.
    for other in (request("cuisine"), request()):
        _, outcome = await tools.run(
            other, conversation_id="c", profile_id=None, lang="fr", role=None
        )
        assert outcome.status is ToolStatus.FAILED
    assert cleared == []


async def test_a_spent_yes_is_logged_as_a_refusal() -> None:
    from .test_action_log import Recorder

    tools, policy, cleared = pantry()
    recorder = Recorder()
    tools._log = recorder  # the registry's action log
    call, _ = tools.submit(request(), conversation_id="c", profile_id=None, lang="fr", role=None)
    grant = policy.grant(call, "confirmation")
    allowed = policy.decide(call, tools.tool("pantry_clear"))  # type: ignore[arg-type]
    assert policy.use([grant.id])  # used by another run meanwhile
    outcome = await tools.execute(call, allowed, lang="fr")
    assert outcome.status is ToolStatus.FAILED and cleared == []
    refused = recorder.lines[-1]
    assert (refused["decision"], refused["status"]) == ("denied", "failed")
