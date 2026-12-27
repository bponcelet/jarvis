"""An irreversible call runs only on a yes bound to it, used once (ticket M3-06)."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from jarvis.services.policy.policy import Overrides, Policy
from jarvis.services.tool_hub import registry as registry_module
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import Decision, Role, ToolCall, ToolStatus
from jarvis.shared.i18n import t

MANIFEST = {
    "id": "pantry", "version": "0.1.0", "scope": "household", "transport": "in-process",
    "entry": "x:y", "capability": {"fr": "gérer le garde-manger", "en": "run the pantry"},
    "tools": [{"name": "pantry.clear", "description": "Empty a list.", "category": "lists",
               "side_effect": "irreversible", "confirm": "list.confirm_clear",
               "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                              "required": ["list"]}}],
}  # fmt: skip


CLEARED = ToolOutcome(ToolStatus.DONE, "list cleared")


def pantry(
    policy: Policy | None = None,
    manifest: dict[str, Any] = MANIFEST,
    outcome: ToolOutcome = CLEARED,
) -> tuple[ToolRegistry, Policy, list[dict[str, Any]]]:
    """A registry with `pantry.clear`, irreversible; the calls it ran go in the list."""
    cleared: list[dict[str, Any]] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        cleared.append(arguments)
        return outcome

    policy = policy or Policy()
    manifest = PluginManifest.model_validate(manifest)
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
    assert outcome.awaiting is not None and outcome.awaiting.arguments == {"list": "courses"}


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


# The interface's yes (PR 2): the registry holds the call it refused, and runs that one.


async def awaiting(
    tools: ToolRegistry, name: str = "courses", profile_id: str | None = None
) -> ToolCall:
    _, outcome = await tools.run(
        request(name), conversation_id="c", profile_id=profile_id, lang="fr", role=None
    )
    assert outcome.awaiting is not None
    return outcome.awaiting


async def test_the_yes_runs_the_call_that_waits_for_it() -> None:
    tools, _, cleared = pantry()
    call = await awaiting(tools)
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.status is ToolStatus.DONE and cleared == [{"list": "courses"}]


async def test_a_yes_runs_its_call_once() -> None:
    tools, _, cleared = pantry()
    call = await awaiting(tools)
    await tools.confirm(call.id, lang="fr")
    _, again = await tools.confirm(call.id, lang="fr")  # a second "oui"
    assert again.status is ToolStatus.FAILED and cleared == [{"list": "courses"}]


async def test_a_yes_runs_only_a_call_the_registry_refused() -> None:
    # Not a call built elsewhere with other arguments: the yes is for the call held.
    tools, _, cleared = pantry()
    await awaiting(tools)
    _, outcome = await tools.confirm("call_made_up", lang="fr")
    assert outcome.status is ToolStatus.FAILED and cleared == []


async def test_each_call_waits_for_its_own_yes() -> None:
    tools, _, cleared = pantry()
    first, second = await awaiting(tools), await awaiting(tools, "cuisine")
    await tools.confirm(second.id, lang="fr")
    assert cleared == [{"list": "cuisine"}]
    await tools.confirm(first.id, lang="fr")
    assert cleared == [{"list": "cuisine"}, {"list": "courses"}]


async def test_a_confirmed_call_that_also_needs_approval_does_not_run() -> None:
    # A parent's purchase: the yes comes first, then the parent's approval (M3-08).
    approval = {
        "lists": dict.fromkeys(("parent", "adult", "teen", "child"), Decision.NEEDS_APPROVAL)
    }
    tools, _, cleared = pantry(Policy(roles={"prf_a": "adult"}, permissions=approval))
    call = await awaiting(tools, profile_id="prf_a")
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.status is ToolStatus.FAILED and cleared == []
    assert outcome.speech == t("tool.needs_approval", "fr")


async def test_a_yes_after_the_permission_was_withdrawn_does_not_run() -> None:
    roles: dict[str, Role] = {"prf_a": "adult"}
    tools, _, cleared = pantry(Policy(roles=roles))
    call = await awaiting(tools, profile_id="prf_a")
    roles["prf_a"] = "guest"  # a parent changed it before the yes
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.status is ToolStatus.FAILED and cleared == []


async def test_the_yes_is_decided_again_and_logged() -> None:
    from .test_action_log import Recorder

    tools, _, _ = pantry()
    recorder = Recorder()
    tools._log = recorder
    call = await awaiting(tools)
    await tools.confirm(call.id, lang="fr")
    decisions = [line["decision"] for line in recorder.lines]
    assert decisions[:2] == ["needs_confirmation", "allowed"]
    assert recorder.lines[-1]["status"] == "done"


def test_the_restatement_is_the_manifest_s_sentence_filled_with_the_call() -> None:
    tools, _, _ = pantry()
    call = ToolCall(
        conversation_id="c",
        profile_id=None,
        tool="pantry.clear",
        arguments={"list": "courses"},
        lang="fr",
    )
    assert tools.restatement(call, "fr") == t("list.confirm_clear", "fr", list="courses")


def test_without_a_sentence_of_its_own_the_restatement_is_the_general_one() -> None:
    plain = {
        **MANIFEST,
        "tools": [{k: v for k, v in MANIFEST["tools"][0].items() if k != "confirm"}],
    }
    tools, _, _ = pantry(manifest=plain)
    call = ToolCall(
        conversation_id="c",
        profile_id=None,
        tool="pantry.clear",
        arguments={"list": "x"},
        lang="fr",
    )
    assert tools.restatement(call, "fr") == t("tool.confirm", "fr")


def test_an_argument_the_sentence_needs_but_the_call_lacks_gives_the_general_one() -> None:
    tools, _, _ = pantry()
    call = ToolCall(
        conversation_id="c", profile_id=None, tool="pantry.clear", arguments={}, lang="fr"
    )
    assert tools.restatement(call, "fr") == t("tool.confirm", "fr")


def test_a_long_argument_is_cut_in_the_restatement() -> None:
    tools, _, _ = pantry()
    call = ToolCall(
        conversation_id="c",
        profile_id=None,
        tool="pantry.clear",
        arguments={"list": "x" * 500},
        lang="fr",
    )
    assert len(tools.restatement(call, "fr")) < 200


async def test_a_call_held_too_long_is_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry_module, "HOLD_S", 0.0)  # its time is up at once
    tools, _, cleared = pantry()
    call = await awaiting(tools)
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.status is ToolStatus.FAILED and cleared == []


async def test_who_said_yes_is_logged_with_the_decision() -> None:
    from .test_action_log import Recorder

    tools, _, _ = pantry(Policy(roles={"prf_a": "adult"}))
    recorder = Recorder()
    tools._log = recorder
    call = await awaiting(tools, profile_id="prf_a")
    await tools.confirm(call.id, lang="fr", given_by="prf_a")
    assert recorder.lines[1]["reason"].endswith("; yes from prf_a")


def test_a_cut_argument_is_said_to_be_cut() -> None:
    tools, _, _ = pantry()
    call = ToolCall(
        conversation_id="c", profile_id=None, tool="pantry.clear", arguments={"list": "x" * 500},
        lang="fr",
    )  # fmt: skip
    assert "x…" in tools.restatement(call, "fr")


def test_an_argument_that_is_not_text_gives_the_general_sentence() -> None:
    tools, _, _ = pantry()
    for value in (["courses", "cuisine"], True, None):
        call = ToolCall(
            conversation_id="c", profile_id=None, tool="pantry.clear", arguments={"list": value},
            lang="fr",
        )  # fmt: skip
        assert tools.restatement(call, "fr") == t("tool.confirm", "fr")


async def test_a_call_whose_time_is_up_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    # Its arguments are not kept in memory past its time, even without another call.
    monkeypatch.setattr(registry_module, "HOLD_S", 0.0)
    tools, _, _ = pantry()
    await awaiting(tools)
    await awaiting(tools, "cuisine")
    await tools.confirm("call_made_up", lang="fr")
    assert tools._awaiting == {}


RESOLVED = {
    **MANIFEST,
    "tools": [
        {**MANIFEST["tools"][0], "resolve": "pantry.find"},
        {"name": "pantry.find", "description": "Find a list.", "category": "lists",
         "side_effect": "none", "hidden": True,
         "parameters": MANIFEST["tools"][0]["parameters"]},
    ],
}  # fmt: skip


def resolving(
    found: ToolOutcome | list[ToolOutcome], policy: Policy | None = None
) -> tuple[ToolRegistry, list[dict[str, Any]], list[str]]:
    """`pantry.clear`, restated from what `pantry.find` gives; the lists it was asked."""
    cleared: list[dict[str, Any]] = []
    asked: list[str] = []

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        cleared.append(arguments)
        return CLEARED

    answers = found if isinstance(found, list) else None

    async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        asked.append(arguments["list"])
        if answers is None:
            assert isinstance(found, ToolOutcome)
            return found
        return answers.pop(0) if len(answers) > 1 else answers[0]

    manifest = PluginManifest.model_validate(RESOLVED)
    handlers = {"pantry.clear": clear, "pantry.find": find}
    tools = ToolRegistry(policy or Policy(), [(manifest, handlers)])
    return tools, cleared, asked


async def test_the_restatement_says_what_the_plugin_resolved_not_the_model_s_words() -> None:
    # Review of M3-06 PR 2: the model's arguments are not read aloud by Jarvis's voice.
    tools, cleared, asked = resolving(ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"}))
    call = await awaiting(tools, "la liste de courses")
    assert asked == ["la liste de courses"] and cleared == []
    assert tools.restatement(call, "fr") == t("list.confirm_clear", "fr", list="courses")
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.status is ToolStatus.DONE and cleared == [{"list": "la liste de courses"}]


async def test_a_call_the_plugin_cannot_resolve_does_not_wait_for_a_yes() -> None:
    # "Vide la liste bidule": no such list, said at once; no pointless "je confirme ?".
    missing = ToolOutcome(ToolStatus.FAILED, "no such list", speech="Pas de liste bidule.")
    tools, cleared, _ = resolving(missing)
    _, outcome = await tools.run(
        request("bidule"), conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert outcome.awaiting is None and outcome.speech == "Pas de liste bidule."
    assert outcome.status is ToolStatus.FAILED and tools._awaiting == {} and cleared == []


async def test_a_resolution_without_what_the_sentence_needs_gives_the_general_one() -> None:
    for data in ({"list": ["a", "b"]}, {"other": "x"}):
        tools, _, _ = resolving(ToolOutcome(ToolStatus.DONE, "found", data))
        call = await awaiting(tools)
        assert tools.restatement(call, "fr") == t("tool.confirm", "fr")


async def test_a_resolution_that_finds_nothing_lets_nothing_wait() -> None:
    # Third review of M3-06 PR 3: a "done" without data would make the check at the yes
    # vacuous; only a parent's approval leaves the sentence general.
    for data in ({}, None):
        tools, cleared, _ = resolving(ToolOutcome(ToolStatus.DONE, "found", data))
        _, outcome = await tools.run(
            request(), conversation_id="c", profile_id=None, lang="fr", role=None
        )
        assert outcome.awaiting is None and outcome.status is ToolStatus.FAILED
        assert cleared == []


async def test_a_yes_refused_for_a_change_is_logged_and_the_call_is_gone() -> None:
    from .test_action_log import Recorder

    tools, cleared, _ = resolving(
        [
            ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"}),
            ToolOutcome(ToolStatus.DONE, "found", {"list": "bricolage"}),
        ]
    )
    recorder = Recorder()
    tools._log = recorder
    call = await awaiting(tools, "la liste")
    await tools.confirm(call.id, lang="fr", given_by="prf_a")
    refused = [ln for ln in recorder.lines if ln["tool"] == "pantry.clear"][-1]
    assert refused["decision"] == "denied" and "changed" in refused["reason"]
    assert refused["reason"].endswith("yes from prf_a")
    _, again = await tools.confirm(call.id, lang="fr")
    assert again.summary == "no call waits for this confirmation" and cleared == []


async def test_a_resolver_denied_at_the_yes_says_so() -> None:
    from .test_action_log import Recorder

    tools, cleared, _ = resolving(
        [
            ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"}),
            ToolOutcome(ToolStatus.FAILED, "denied", speech=t("tool.denied", "fr")),
        ]
    )
    tools._log = Recorder()
    call = await awaiting(tools)
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.speech == t("tool.denied", "fr") and cleared == []


async def test_a_resolved_name_is_cut_too() -> None:
    tools, _, _ = resolving(ToolOutcome(ToolStatus.DONE, "found", {"list": "x" * 500}))
    call = await awaiting(tools)
    assert "x…" in tools.restatement(call, "fr")


async def test_nothing_is_resolved_for_a_call_that_does_not_wait() -> None:
    tools, _, asked = resolving(ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"}))
    # A guest's lists are denied by default (M3-05): no "je confirme ?", nothing read.
    _, outcome = await tools.run(
        request(), conversation_id="c", profile_id=None, lang="fr", role="guest"
    )
    assert outcome.denied and asked == []


async def test_the_resolution_is_decided_by_policy_and_logged() -> None:
    from .test_action_log import Recorder

    tools, _, _ = resolving(ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"}))
    recorder = Recorder()
    tools._log = recorder
    await awaiting(tools)
    decided = [(ln["tool"], ln["decision"]) for ln in recorder.lines if ln["kind"] == "decided"]
    assert decided == [("pantry.clear", "needs_confirmation"), ("pantry.find", "allowed")]


async def test_the_resolution_follows_the_household_s_cells_as_its_call_does() -> None:
    # Review of M3-06 PR 3: a guest a parent gave the lists to may clear one. Decided on
    # the table alone, as stop or export are, its resolution would be denied.
    cells = Overrides(roles={("guest", "lists"): Decision.ALLOWED})
    found = ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"})
    tools, cleared, asked = resolving(found, Policy(overrides=lambda: cells))
    _, outcome = await tools.run(
        request(), conversation_id="c", profile_id=None, lang="fr", role="guest"
    )
    assert outcome.awaiting is not None and asked == ["courses"]
    assert tools.restatement(outcome.awaiting, "fr") == RESTATED_COURSES
    _, done = await tools.confirm(outcome.awaiting.id, lang="fr")
    assert done.status is ToolStatus.DONE and cleared == [{"list": "courses"}]


async def test_a_resolution_not_done_is_a_failure_and_nothing_waits() -> None:
    tools, cleared, _ = resolving(ToolOutcome(ToolStatus.UNVERIFIED, "unsure"))
    _, outcome = await tools.run(
        request(), conversation_id="c", profile_id=None, lang="fr", role=None
    )
    assert outcome.status is ToolStatus.FAILED and outcome.awaiting is None and cleared == []


RESTATED_COURSES = t("list.confirm_clear", "fr", list="courses")


async def test_a_yes_for_what_changed_since_the_restatement_does_not_run() -> None:
    # Second review of M3-06 PR 3: "la liste" was the only list, courses; it went, and
    # bricolage is now the only one. The yes was for courses: nothing is cleared.
    tools, cleared, asked = resolving(
        [
            ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"}),
            ToolOutcome(ToolStatus.DONE, "found", {"list": "bricolage"}),
        ]
    )
    call = await awaiting(tools, "la liste")
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.status is ToolStatus.FAILED and cleared == [] and len(asked) == 2
    assert outcome.speech == t("confirm.changed", "fr")


async def test_a_yes_for_what_is_still_there_runs_once_resolved_again() -> None:
    tools, cleared, asked = resolving(ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"}))
    call = await awaiting(tools)
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.status is ToolStatus.DONE and asked == ["courses", "courses"]
    assert cleared == [{"list": "courses"}]


async def test_a_cell_asking_approval_restates_generally_and_asks_it_after_the_yes() -> None:
    # Second review of M3-06 PR 3: the approval is for the clear, never for its reading.
    cells = Overrides(roles={("child", "lists"): Decision.NEEDS_APPROVAL})
    found = ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"})
    tools, cleared, asked = resolving(found, Policy(overrides=lambda: cells))
    _, outcome = await tools.run(
        request(), conversation_id="c", profile_id=None, lang="fr", role="child"
    )
    assert outcome.awaiting is not None and asked == []
    assert tools.restatement(outcome.awaiting, "fr") == t("tool.confirm", "fr")
    _, after = await tools.confirm(outcome.awaiting.id, lang="fr")
    assert after.speech == t("tool.needs_approval", "fr") and cleared == []


def test_two_plugins_cannot_offer_the_same_tool() -> None:
    from jarvis.services.tool_hub.manifest import ManifestError

    manifest = PluginManifest.model_validate(MANIFEST)
    other = PluginManifest.model_validate({**MANIFEST, "id": "cellar"})

    async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return CLEARED

    with pytest.raises(ManifestError, match="exists already"):
        ToolRegistry(
            Policy(), [(manifest, {"pantry.clear": clear}), (other, {"pantry.clear": clear})]
        )


async def test_a_yes_after_the_cell_changed_is_refused_with_that_reason() -> None:
    from .test_action_log import Recorder

    state = {"cells": Overrides(roles={("child", "lists"): Decision.NEEDS_APPROVAL})}
    found = ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"})
    tools, cleared, _ = resolving(found, Policy(overrides=lambda: state["cells"]))
    recorder = Recorder()
    tools._log = recorder
    _, outcome = await tools.run(
        request(), conversation_id="c", profile_id=None, lang="fr", role="child"
    )
    assert outcome.awaiting is not None
    state["cells"] = Overrides()  # a parent lifted the approval meanwhile
    await tools.confirm(outcome.awaiting.id, lang="fr")
    refused = [ln for ln in recorder.lines if ln["tool"] == "pantry.clear"][-1]
    assert "permission changed" in refused["reason"] and cleared == []
    assert refused["reason"].endswith("; yes heard")


async def test_a_yes_after_the_permission_was_withdrawn_is_logged_with_that_reason() -> None:
    # Fifth review of M3-06 PR 3: the resolver denied at the yes is a permission change,
    # not a change of what the call acts on.
    from .test_action_log import Recorder

    roles: dict[str, Role] = {"prf_a": "adult"}
    found = ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"})
    tools, cleared, _ = resolving(found, Policy(roles=roles))
    recorder = Recorder()
    tools._log = recorder
    call = await awaiting(tools, profile_id="prf_a")
    roles["prf_a"] = "guest"  # a parent changed it before the yes
    _, outcome = await tools.confirm(call.id, lang="fr")
    refused = [ln for ln in recorder.lines if ln["tool"] == "pantry.clear"][-1]
    assert "permission changed" in refused["reason"] and cleared == []
    assert outcome.status is ToolStatus.FAILED and outcome.speech == t("tool.denied", "fr")


async def test_a_call_whose_resolution_failed_closes_its_log_line() -> None:
    # A "needs_confirmation" line with nothing after it would read as a yes never given.
    from .test_action_log import Recorder

    missing = ToolOutcome(ToolStatus.FAILED, "no such list", speech="Pas de liste bidule.")
    tools, _, _ = resolving(missing)
    recorder = Recorder()
    tools._log = recorder
    await tools.run(request("bidule"), conversation_id="c", profile_id=None, lang="fr", role=None)
    lines = [ln for ln in recorder.lines if ln["tool"] == "pantry.clear"]
    assert [ln["decision"] for ln in lines] == ["needs_confirmation", "denied"]
    assert lines[-1]["reason"] == "refused: not held: no such list"


async def test_a_plugin_summary_stays_out_of_the_application_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Sixth review of M3-06 PR 3: a plugin's summary may hold the person's words.
    from .test_action_log import Recorder

    missing = ToolOutcome(ToolStatus.FAILED, "no list named bidule", speech="Pas de liste.")
    tools, _, _ = resolving(missing)
    recorder = Recorder()
    tools._log = recorder
    with caplog.at_level(logging.INFO):
        await tools.run(
            request("bidule"), conversation_id="c", profile_id=None, lang="fr", role=None
        )
    assert "bidule" not in caplog.text and "not held" in caplog.text
    assert recorder.lines[-1]["reason"] == "refused: not held: no list named bidule"


async def test_a_yes_while_the_log_is_down_says_so_in_its_reason() -> None:
    from .test_action_log import Recorder

    found = ToolOutcome(ToolStatus.DONE, "found", {"list": "courses"})
    tools, cleared, _ = resolving(found)
    recorder = Recorder()
    tools._log = recorder
    call = await awaiting(tools)
    recorder.failing = True
    _, outcome = await tools.confirm(call.id, lang="fr")
    assert outcome.summary == "not run: the action log is unavailable" and cleared == []
    assert outcome.speech == t("tool.failed", "fr")
