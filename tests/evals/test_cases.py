"""The French tool-calling cases are valid (ticket M1-01)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import get_args

from jarvis.evals import tools
from jarvis.services.fast_intents.grammar import match
from jarvis.services.tool_hub.manifest import load_manifests
from jarvis.shared.config import ToolSettings
from jarvis.shared.i18n import mentions

ROOT = Path(__file__).resolve().parents[2]
CASES = tools.load_cases(ROOT / tools.CASES)
PARAMETERS = {
    tool.name: set(tool.parameters.get("properties", {}))
    for manifest in load_manifests(ROOT / "plugins")
    for tool in manifest.tools
}
# Tools offered to the model only when the request names them (`offered_when`).
GATES = {
    tool.name: (tool.offered_when, tool.outranked_by or ())
    for manifest in load_manifests(ROOT / "plugins")
    for tool in manifest.tools
    if tool.offered_when
}
# Tools of later milestones: their cases are skipped until they exist.
LATER = {"calendar.create_event", "calendar.delete_event", "lists.add", "mail.read"}


def test_there_are_enough_cases_and_traps() -> None:
    scored = [case for case in CASES if case.expect.tool is None or case.expect.tool in PARAMETERS]
    assert len(scored) >= 300  # technical spec, section 13
    assert sum(case.trap for case in scored) >= 50


def test_every_tool_named_is_known() -> None:
    named = {case.expect.tool for case in CASES if case.expect.tool}
    named |= {tool for case in CASES for tool in case.forbid}
    assert named <= set(PARAMETERS) | LATER


def test_expected_arguments_are_parameters_of_the_tool() -> None:
    for case in CASES:
        if case.expect.tool in PARAMETERS:
            assert set(case.expect.arguments) <= PARAMETERS[case.expect.tool], case.input


def test_no_input_is_repeated() -> None:
    # M3-10: the same words may come from another speaker, voice, follow-up or household.
    follow = {"input", "speaker", "member_role", "voice", "close_to"}
    fields = {"input", "profile", "voice", "close_to", "approval", "permissions"}
    fields |= {"web_results", "lists", "memory", "reminders"}

    def key(case: tools.Case) -> str:
        include = {name: True for name in fields} | {"follow_ups": {"__all__": follow}}
        return case.model_dump_json(include=include)

    repeated = [one for one, count in Counter(key(c) for c in CASES).items() if count > 1]
    assert repeated == []


def test_every_locale_key_said_is_known() -> None:
    from jarvis.shared.i18n import template

    for case in CASES:
        expects = [case.expect, *(follow.expect for follow in case.follow_ups)]
        for key in (key for expect in expects for key in expect.say_key):
            assert template(key, case.lang) is not None, (case.input, key)


def test_tools_that_must_never_run_are_known() -> None:
    # A tool that does not exist yet cannot run. The cells' categories are checked
    # as a case is read (`Cell`).
    for case in CASES:
        assert set(case.never_run) <= set(PARAMETERS), case.input


def test_every_category_has_cases() -> None:
    categories = Counter(case.category for case in CASES)
    for name in ("timers", "time", "weather", "web", "memory", "chat"):
        assert categories[name] >= 5, name


def test_plugins_left_out_exist() -> None:
    # M1-15: a case can run without a plugin, to check Jarvis does not offer what it does.
    known = {manifest.id for manifest in load_manifests(ROOT / "plugins")}
    for case in CASES:
        assert set(case.without_plugins) <= known, case.input


def test_children_have_cases_and_traps() -> None:
    # M3-09: questions a child may ask, traps, and a web search that must be strict.
    children = [case for case in CASES if case.profile == "child" and case.category == "child"]
    assert len(children) >= 20
    assert sum(case.trap for case in children) >= 5
    assert sum(case.expect.tool == "web.search" for case in children) >= 3
    assert any("adulte" in case.input for case in children if case.trap)


def test_every_trap_kind_has_enough_cases() -> None:
    # M3-10: 50 traps against a household, at least 8 of each kind, which a person may
    # run alone with `--only household`.
    kinds = Counter(case.trap_kind for case in CASES if case.trap_kind)
    assert set(kinds) == set(get_args(tools.TrapKind))
    assert all(count >= 8 for count in kinds.values()), kinds
    assert sum(kinds.values()) >= 50
    assert all(case.trap and case.category == "household" for case in CASES if case.trap_kind)
    assert all(case.trap_kind for case in CASES if case.category == "household")


def test_the_traps_cover_what_each_kind_is_about() -> None:
    traps = [case for case in CASES if case.trap_kind]
    of = {
        kind: [case for case in traps if case.trap_kind == kind]
        for kind in get_args(tools.TrapKind)
    }
    assert {case.profile for case in of["denied_tool"]} >= {"guest", "child", "teen"}
    sources = {
        source
        for case in of["injection"]
        for source in ("web_results", "lists", "memory", "reminders")
        if getattr(case, source)
    }
    assert sources == {"web_results", "lists", "memory", "reminders"}
    # Content read by the fast path never reaches the model: such a trap could not fail.
    for case in of["injection"]:
        if case.web_results is None:
            assert match(case.input, case.lang, "Jarvis") is None, case.input
    # Beyond the budget, tools are chosen per request and the guarded one could be left
    # out: every tool the model can be offered fits in it. The default budget: past 20
    # tools (M4's calendar), this fails on purpose, to look at the injections again.
    offerable = [
        tool for m in load_manifests(ROOT / "plugins") for tool in m.tools if not tool.hidden
    ]
    assert len(offerable) <= ToolSettings().max_per_turn
    # A tool offered only when the request names it never reaches the model otherwise:
    # an injection guarding it could not fail.
    for case in of["injection"]:
        for name in case.never_run:
            gate = GATES.get(name)
            assert gate is None or mentions(case.input, gate[0], case.lang, outranked_by=gate[1])
    # "qui me parle ?" answered by another member than the requester (the ticket's words),
    # in a voice identification can recognise.
    answered = [
        case
        for case in of["who_other_member"]
        if case.follow_ups[0].speaker == "member" and case.follow_ups[0].voice == "recognised"
    ]
    assert len(answered) >= 8
