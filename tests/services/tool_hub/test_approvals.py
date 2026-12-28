"""A call that needs a parent's approval waits for it in the registry (ticket M3-08, PR 2):
asked of the parents' phones (`Approver`), run once on the first valid "Allow", refused
on "Deny", after 10 minutes, after "stop everything" or a restart; every step logged in
`approval` and `action_log`; the result handed back for the requester."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from jarvis.services.household.store import Household
from jarvis.services.policy.policy import Overrides, Policy
from jarvis.services.tool_hub.approvals import ApprovalEnd, ApprovalRequest, ApprovalResult
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import Decision, Role, ToolStatus
from jarvis.shared.i18n import t

MANIFEST = {
    "id": "shop", "version": "0.1.0", "scope": "household", "transport": "in-process",
    "entry": "x:y", "capability": {"fr": "gérer les listes", "en": "run the lists"},
    "safe_search": True,
    "tools": [
        {"name": "shop.add", "description": "Add an item.", "category": "lists",
         "side_effect": "reversible",
         "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                        "required": ["item"]}},
        {"name": "shop.read", "description": "Read a list.", "category": "lists",
         "side_effect": "none",
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
        {"name": "shop.prices", "description": "Read prices.", "category": "info",
         "side_effect": "none",
         "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                        "required": ["item"]}},
        {"name": "shop.clear", "description": "Empty a list.", "category": "lists",
         "side_effect": "irreversible", "confirm": "list.confirm_clear",
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
        {"name": "shop.drop", "description": "Drop a list.", "category": "lists",
         "side_effect": "reversible", "ask": "list.ask_clear", "resolve": "shop.find",
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
        {"name": "shop.find", "description": "Find a list.", "category": "lists",
         "side_effect": "none", "hidden": True,
         "parameters": {"type": "object", "properties": {"list": {"type": "string"}},
                        "required": ["list"]}},
    ],
}  # fmt: skip

KID, TEEN, MUM, DAD = "prf_kid", "prf_teen", "prf_mum", "prf_dad"
ADD = ToolCallRequest(id="a1", name="shop_add", arguments={"item": "bonbons"})
DROP = ToolCallRequest(id="d1", name="shop_drop", arguments={"list": "la liste"})
ASKED, NOBODY = t("approval.asked", "fr"), t("approval.nobody", "fr")
DENIED, EXPIRED = t("approval.denied", "fr"), t("approval.expired", "fr")


class Phones:
    """The parents' phones (the Telegram channel, PR 5), in memory."""

    def __init__(self, *, reachable: bool = True) -> None:
        self.asked: list[ApprovalRequest] = []
        self.closed: list[tuple[str, ApprovalEnd]] = []
        self.reach = reachable

    def reachable(self) -> bool:
        return self.reach

    async def ask(self, request: ApprovalRequest) -> None:
        self.asked.append(request)

    async def closed_(self, approval_id: str, end: ApprovalEnd) -> None:
        self.closed.append((approval_id, end))


class Desk:
    """A household (the action log in SQLite), the shop plugin, and what came back."""

    def __init__(
        self,
        *,
        phones: Phones | None = None,
        approval_s: float = 600.0,
        clock: Any = None,
        logged: bool = True,
    ) -> None:
        self.home, _ = Household.open("sqlite:///:memory:")
        self.roles: dict[str, Role] = {KID: "child", TEEN: "teen", MUM: "parent", DAD: "parent"}
        self.cells = {("child", "lists"): Decision.NEEDS_APPROVAL}
        policy_options: dict[str, Any] = {} if clock is None else {"clock": clock}
        self.policy = Policy(
            roles=self.roles, overrides=lambda: Overrides(roles=dict(self.cells)), **policy_options
        )
        self.ran: list[dict[str, Any]] = []
        self.results: list[ApprovalResult] = []

        self.gate: asyncio.Event | None = None  # set: the call waits for it, then ends
        self.fail = False  # the shop answers `failed`, having added nothing

        async def add(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            if self.gate is not None:
                await self.gate.wait()
            if self.fail:
                return ToolOutcome(ToolStatus.FAILED, "the shop is closed")
            self.ran.append(arguments)
            return ToolOutcome(ToolStatus.DONE, "added", speech="C'est noté.")

        async def read(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            return ToolOutcome(ToolStatus.DONE, "read", data={"items": ["pain"]})

        async def clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.ran.append(arguments)
            return ToolOutcome(ToolStatus.DONE, "cleared")

        async def told(result: ApprovalResult) -> None:
            self.results.append(result)

        async def prices(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            return ToolOutcome(ToolStatus.DONE, "priced", data={"price": "2 euros"})

        self.target = "courses"
        self.found = ToolStatus.DONE  # how shop.find ends
        self.find_gate: asyncio.Event | None = None  # set: reads from `gate_from` wait
        self.gate_from = 2  # the first read that waits (2: the re-read at "Allow")
        self.read_by: list[str | None] = []
        self.safe: list[str | None] = []  # each read's safe search (M3-09)

        async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.read_by.append(context.profile_id)
            self.safe.append(context.safe_search)
            if self.find_gate is not None and len(self.read_by) >= self.gate_from:
                await self.find_gate.wait()
            return ToolOutcome(self.found, "found", data={"list": self.target})

        async def drop(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.ran.append(arguments)
            return ToolOutcome(ToolStatus.DONE, "dropped")

        handlers = {
            "shop.add": add,
            "shop.read": read,
            "shop.clear": clear,
            "shop.prices": prices,
            "shop.find": find,
            "shop.drop": drop,
        }
        self.tools = ToolRegistry(
            self.policy,
            [(PluginManifest.model_validate(MANIFEST), handlers)],
            action_log=self.home.action_log() if logged else None,
            approval_s=approval_s,
        )
        self.phones = phones
        if phones is not None:
            self.tools.approver = _Approver(phones)
        self.tools.on_approval_result = told

    async def ask(self, request: ToolCallRequest = ADD, profile_id: str = KID) -> ToolOutcome:
        _, outcome = await self.tools.run(
            request, conversation_id="c", profile_id=profile_id, lang="fr", role=None
        )
        await settle()
        return outcome

    def approval_id(self) -> str:
        assert self.phones is not None and self.phones.asked
        return self.phones.asked[-1].id

    async def answer(self, profile_id: str | None, *, allow: bool = True) -> Any:
        answered = await self.tools.answer_approval(
            self.approval_id(), profile_id=profile_id, allow=allow
        )
        await settle()
        return answered

    def statuses(self) -> list[str]:
        return [row.status for row in self.home.action_log().approvals()]

    def lines(self) -> list[tuple[str, str, str]]:
        return [(line.tool, line.decision, line.status) for line in self.home.action_log().lines()]


class _Approver:
    """`Approver` over `Phones` (whose `closed` is the list of what was closed)."""

    def __init__(self, phones: Phones) -> None:
        self.phones = phones

    def reachable(self) -> bool:
        return self.phones.reachable()

    async def ask(self, request: ApprovalRequest) -> None:
        await self.phones.ask(request)

    async def closed(self, approval_id: str, end: ApprovalEnd) -> None:
        await self.phones.closed_(approval_id, end)


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_a_call_that_needs_approval_is_asked_and_waits() -> None:
    desk = Desk(phones=Phones())
    outcome = await desk.ask()
    assert outcome.speech == ASKED and outcome.status is ToolStatus.FAILED
    assert desk.ran == [] and desk.statuses() == ["pending"]
    (request,) = desk.phones.asked  # type: ignore[union-attr]
    assert request.call.tool == "shop.add" and request.call.profile_id == KID
    assert request.id == desk.home.action_log().approvals()[0].id
    assert desk.lines() == [("shop.add", "needs_approval", "decided")]


async def test_a_parent_s_allow_runs_it_once_and_the_result_goes_to_the_requester() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    answered = await desk.answer(MUM)
    assert answered.accepted and desk.ran == [{"item": "bonbons"}]
    (row,) = desk.home.action_log().approvals()
    assert (row.status, row.answered_by) == ("allowed", MUM)
    (result,) = desk.results
    assert result.call.profile_id == KID and result.outcome.status is ToolStatus.DONE
    assert result.outcome.speech == "C'est noté."
    assert desk.phones.closed == [(row.id, ApprovalEnd("allowed", MUM, ToolStatus.DONE))]  # type: ignore[union-attr]
    assert desk.lines()[-2:] == [
        ("shop.add", "allowed", "decided"),
        ("shop.add", "allowed", "done"),
    ]
    again = await desk.answer(DAD)  # the first answer decided
    assert not again.accepted and desk.ran == [{"item": "bonbons"}]


async def test_a_parent_s_deny_runs_nothing() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    answered = await desk.answer(DAD, allow=False)
    assert answered.accepted and desk.ran == [] and desk.statuses() == ["denied"]
    (result,) = desk.results
    assert result.outcome.status is ToolStatus.FAILED and result.outcome.speech == DENIED
    assert desk.lines()[-1] == ("shop.add", "denied", "decided")
    assert not (await desk.answer(MUM)).accepted and desk.ran == []


async def test_with_no_answer_in_time_it_is_denied() -> None:
    desk = Desk(phones=Phones(), approval_s=0.05)
    await desk.ask()
    await asyncio.sleep(0.1)
    await settle()
    assert desk.statuses() == ["expired"] and desk.ran == []
    (result,) = desk.results
    assert result.outcome.speech == EXPIRED
    assert desk.phones.closed[-1][1] == ApprovalEnd("expired", None)  # type: ignore[union-attr]
    assert not (await desk.answer(MUM)).accepted and desk.ran == []


async def test_a_teen_or_a_child_pressing_allow_is_refused() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    for who in (TEEN, KID, None, "prf_unknown"):
        answered = await desk.answer(who)
        assert not answered.accepted
    assert desk.ran == [] and desk.statuses() == ["pending"] and desk.results == []
    assert (await desk.answer(MUM)).accepted and desk.ran == [{"item": "bonbons"}]


async def test_an_account_that_is_no_longer_a_parent_s_is_refused() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    desk.roles[DAD] = "adult"
    assert not (await desk.answer(DAD)).accepted and desk.ran == []


async def test_a_parent_may_approve_their_own_request() -> None:
    desk = Desk(phones=Phones())
    desk.cells[("parent", "lists")] = Decision.NEEDS_APPROVAL
    await desk.ask(profile_id=MUM)
    assert (await desk.answer(MUM)).accepted and desk.ran == [{"item": "bonbons"}]


async def test_an_answer_after_stop_everything_is_refused() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    halted = await desk.tools.halt(lang="fr")
    await settle()
    assert halted.denied == ["shop.add"] and desk.statuses() == ["denied"]
    assert desk.phones.closed[-1][1] == ApprovalEnd("stopped", None)  # type: ignore[union-attr]
    assert not (await desk.answer(MUM)).accepted and desk.ran == []


async def test_an_answer_after_the_requester_s_role_changed_runs_what_policy_now_allows() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    desk.cells[("child", "lists")] = Decision.DENIED  # a parent closed the cell meanwhile
    answered = await desk.answer(MUM)
    assert answered.accepted and desk.ran == []  # `policy` decides again when it runs
    (result,) = desk.results
    assert result.outcome.status is ToolStatus.FAILED


async def test_a_read_in_an_approval_cell_is_denied_and_never_asked() -> None:
    desk = Desk(phones=Phones())
    outcome = await desk.ask(
        ToolCallRequest(id="r1", name="shop_read", arguments={"list": "courses"})
    )
    assert outcome.speech == t("approval.no_reads", "fr") and outcome.status is ToolStatus.FAILED
    assert desk.phones.asked == [] and desk.statuses() == []  # type: ignore[union-attr]


async def test_without_phones_it_needs_approval_as_before() -> None:
    desk = Desk()
    outcome = await desk.ask()
    assert outcome.speech == t("tool.needs_approval", "fr") and desk.statuses() == []


async def test_with_no_parent_to_reach_nothing_waits() -> None:
    desk = Desk(phones=Phones(reachable=False))
    outcome = await desk.ask()
    assert outcome.speech == NOBODY and desk.phones.asked == []  # type: ignore[union-attr]
    assert desk.statuses() == []


async def test_an_unknown_approval_is_refused() -> None:
    desk = Desk(phones=Phones())
    answered = await desk.tools.answer_approval("apv_unknown", profile_id=MUM, allow=True)
    assert not answered.accepted


async def test_an_approval_that_cannot_be_recorded_is_not_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jarvis.services.household.action_log import ActionLog
    from jarvis.services.tool_hub.audit import ActionLogError

    def locked(self: ActionLog, *_: Any, **__: Any) -> str:
        raise ActionLogError("the action log could not ask (OperationalError)")

    monkeypatch.setattr(ActionLog, "asked", locked)
    desk = Desk(phones=Phones())
    outcome = await desk.ask()
    assert outcome.speech == t("tool.failed", "fr") and desk.phones.asked == []  # type: ignore[union-attr]


async def test_a_voice_yes_never_approves() -> None:
    # An irreversible call in an approval cell: the yes is the requester's, the approval
    # a parent's, on the phone; the yes alone runs nothing (AGENTS rule 3).
    desk = Desk(phones=Phones())
    clear = ToolCallRequest(id="c1", name="shop_clear", arguments={"list": "courses"})
    outcome = await desk.ask(clear)
    assert outcome.awaiting is not None and desk.phones.asked == []  # type: ignore[union-attr]
    _, confirmed = await desk.tools.confirm(outcome.awaiting.id, lang="fr")
    await settle()
    assert confirmed.speech == ASKED and desk.ran == []
    assert len(desk.phones.asked) == 1  # type: ignore[union-attr]


async def test_the_yes_lasts_as_long_as_the_approval_waits() -> None:
    # The yes holds 60 s; a parent who answers after 5 minutes still runs the call.
    now = [1000.0]
    desk = Desk(phones=Phones(), clock=lambda: now[0])
    clear = ToolCallRequest(id="c1", name="shop_clear", arguments={"list": "courses"})
    outcome = await desk.ask(clear)
    assert outcome.awaiting is not None
    await desk.tools.confirm(outcome.awaiting.id, lang="fr")
    await settle()
    now[0] += 300.0
    assert (await desk.answer(MUM)).accepted and desk.ran == [{"list": "courses"}]


async def test_the_approval_lasts_ten_minutes_by_default() -> None:
    from jarvis.services.tool_hub.registry import APPROVAL_S

    assert APPROVAL_S == 600.0


@pytest.mark.parametrize("failure", ["raises", "not first"])
async def test_an_allow_that_cannot_be_recorded_runs_nothing(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # The record decides (ADR 0021): a row gone or expired by another start refuses it.
    from jarvis.services.household.action_log import ActionLog
    from jarvis.services.tool_hub.audit import ActionLogError

    desk = Desk(phones=Phones())
    await desk.ask()

    def answered(self: ActionLog, *_: Any, **__: Any) -> bool:
        if failure == "raises":
            raise ActionLogError("the action log could not answer (OperationalError)")
        return False

    monkeypatch.setattr(ActionLog, "answered", answered)
    await desk.answer(MUM)
    assert desk.ran == []
    (result,) = desk.results
    assert result.outcome.speech == t("tool.failed", "fr") and result.status == "failed"
    assert desk.phones.closed[-1][1] == ApprovalEnd("failed", MUM)  # type: ignore[union-attr]


async def test_the_answer_returns_at_once_and_the_call_runs_on_its_own() -> None:
    # The phones' channel is not held by a slow tool, nor cuts it when it stops.
    desk = Desk(phones=Phones())
    desk.gate = asyncio.Event()
    await desk.ask()
    answering = asyncio.ensure_future(desk.answer(MUM))
    answered = await answering
    assert answered.accepted and desk.ran == [] and desk.results == []
    desk.gate.set()
    await settle()
    assert desk.ran == [{"item": "bonbons"}] and len(desk.results) == 1


async def test_stop_everything_while_the_approved_call_runs_is_told_unknown() -> None:
    desk = Desk(phones=Phones())
    desk.gate = asyncio.Event()
    await desk.ask()
    await desk.answer(MUM)
    await desk.tools.halt(lang="fr")
    await settle()
    (result,) = desk.results
    assert result.outcome.status is ToolStatus.UNVERIFIED and desk.ran == []
    end = ApprovalEnd("allowed", MUM, ToolStatus.UNVERIFIED)
    assert desk.phones.closed[-1][1] == end  # type: ignore[union-attr]


async def test_stop_everything_between_the_yes_and_the_allow_refuses_it() -> None:
    desk = Desk(phones=Phones())
    clear = ToolCallRequest(id="c1", name="shop_clear", arguments={"list": "courses"})
    outcome = await desk.ask(clear)
    assert outcome.awaiting is not None
    await desk.tools.confirm(outcome.awaiting.id, lang="fr")
    await settle()
    await desk.tools.halt(lang="fr")
    assert not (await desk.answer(MUM)).accepted and desk.ran == []
    assert desk.statuses() == ["denied"]


async def test_beyond_the_limit_the_oldest_approval_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jarvis.services.tool_hub import registry as registry_module

    monkeypatch.setattr(registry_module, "MAX_APPROVING", 1)
    desk = Desk(phones=Phones())
    await desk.ask()
    await desk.ask(ToolCallRequest(id="a2", name="shop_add", arguments={"item": "chips"}))
    assert desk.statuses() == ["expired", "pending"]
    (result,) = desk.results
    assert result.outcome.summary == "too many approvals waited" and result.status == "expired"


async def test_an_answer_after_jarvis_stops_is_refused() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    await desk.tools.aclose()
    assert not (await desk.answer(MUM)).accepted and desk.ran == []
    assert desk.statuses() == ["expired"]


async def test_a_phone_that_fails_is_logged_by_its_type_and_the_call_still_waits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Broken(Phones):
        async def ask(self, request: ApprovalRequest) -> None:
            raise RuntimeError("https://api.telegram.org/botSECRET/sendMessage")

    desk = Desk(phones=Broken())
    with caplog.at_level("WARNING"):
        await desk.ask()
    assert desk.statuses() == ["pending"]
    assert "RuntimeError" in caplog.text and "SECRET" not in caplog.text


async def test_an_approved_call_still_running_when_jarvis_stops_is_told_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jarvis.services.tool_hub import registry as registry_module

    monkeypatch.setattr(registry_module, "HALT_WAIT_S", 0.01)
    desk = Desk(phones=Phones())
    desk.gate = asyncio.Event()
    await desk.ask()
    await desk.answer(MUM)
    await desk.tools.aclose()  # cuts it: nothing runs against plugins that stop
    assert len(desk.results) == 1  # told before the plugins stop
    desk.gate.set()
    await settle()
    assert desk.ran == [] and desk.statuses() == ["allowed"]
    assert (await desk.ask()).speech == t("tool.needs_approval", "fr")  # nothing asked now
    (result,) = desk.results
    assert result.outcome.status is ToolStatus.UNVERIFIED
    assert result.outcome.speech == t("tool.interrupted", "fr")


async def test_stop_everything_after_the_allow_before_it_runs_is_recorded_denied() -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    answering = desk.tools.answer_approval(desk.approval_id(), profile_id=MUM, allow=True)
    assert (await answering).accepted  # its task has not run yet
    await desk.tools.halt(lang="fr")
    await settle()
    assert desk.ran == [] and desk.statuses() == ["denied"]
    assert desk.phones.closed[-1][1] == ApprovalEnd("stopped", MUM)  # type: ignore[union-attr]


# --- PR 5b: the parent's message reads the target, as that parent's own read ------------


async def test_a_parent_s_message_shows_the_target_read_as_their_own_read() -> None:
    desk = Desk(phones=Phones())
    assert (await desk.ask(DROP)).speech == ASKED
    request = desk.phones.asked[-1]  # type: ignore[union-attr]
    text = await desk.tools.approval_text(request, MUM, "fr")
    assert text == t("list.ask_clear", "fr", list="courses")
    assert desk.read_by == [MUM]  # read for this parent, as their read (rule 3)
    assert ("shop.find", "allowed", "done") in desk.lines()
    assert desk.ran == []  # a read only: the call itself still waits


async def test_a_parent_whose_cell_denies_the_read_gets_the_general_sentence() -> None:
    desk = Desk(phones=Phones())
    desk.cells[("parent", "lists")] = Decision.DENIED
    await desk.ask(DROP)
    text = await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    assert text == t("approval.action", "fr", tool="shop.drop")
    assert desk.read_by == []


async def test_a_tool_without_resolve_reads_nothing_for_the_message() -> None:
    desk = Desk(phones=Phones())
    await desk.ask(ADD)
    text = await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    assert text == desk.tools.approval_action(desk.phones.asked[-1].call, "fr")  # type: ignore[union-attr]
    assert desk.read_by == []


async def test_the_parent_s_read_is_decided_for_their_role_not_the_requester_s() -> None:
    # The child's voice said "child" (M3-09): the parent who reads is still a parent.
    desk = Desk(phones=Phones())
    await desk.tools.run(DROP, conversation_id="c", profile_id=KID, lang="fr", role="child")
    await settle()
    request = desk.phones.asked[-1]  # type: ignore[union-attr]
    assert await desk.tools.approval_text(request, MUM, "fr") == t(
        "list.ask_clear", "fr", list="courses"
    )
    assert desk.safe == [None]  # no child's filter on a parent's read


async def test_a_read_that_did_not_end_done_shows_nothing_of_what_it_returned() -> None:
    desk = Desk(phones=Phones())
    desk.found = ToolStatus.UNVERIFIED
    await desk.ask(DROP)
    request = desk.phones.asked[-1]  # type: ignore[union-attr]
    assert await desk.tools.approval_text(request, MUM, "fr") == t(
        "approval.action", "fr", tool="shop.drop"
    )


async def test_an_approval_gone_reads_nothing() -> None:
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    request = desk.phones.asked[-1]  # type: ignore[union-attr]
    await desk.answer(DAD, allow=False)
    assert await desk.tools.approval_text(request, MUM, "fr") == t(
        "approval.action", "fr", tool="shop.drop"
    )
    assert desk.read_by == []


async def test_the_target_is_read_again_at_allow_and_nothing_runs_if_it_changed() -> None:
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    desk.target = "bricolage"  # "la liste" names another list now
    await desk.answer(MUM)
    assert desk.ran == []
    assert desk.read_by == [MUM, MUM]  # read again as the parent who pressed
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end.status == "changed" and end.by == MUM
    (result,) = desk.results
    assert result.outcome.status is ToolStatus.FAILED
    assert result.outcome.speech == t("confirm.changed", "fr")


async def test_stop_everything_while_the_target_is_read_again_runs_nothing() -> None:
    desk = Desk(phones=Phones())
    desk.find_gate = asyncio.Event()
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    await desk.answer(MUM)  # the re-read now waits
    await desk.tools.halt(lang="fr")
    await settle()
    assert desk.ran == []
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end == ApprovalEnd("stopped", MUM)
    (result,) = desk.results
    assert result.outcome.speech == t("confirm.not_done", "fr")


async def test_a_read_withdrawn_from_the_parent_at_allow_ends_failed_not_changed() -> None:
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    desk.cells[("parent", "lists")] = Decision.DENIED
    await desk.answer(MUM)
    await settle()
    assert desk.ran == []
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end == ApprovalEnd("failed", MUM)
    (result,) = desk.results
    assert result.outcome.speech == t("tool.failed", "fr")
    summaries = [line.summary for line in desk.home.action_log().lines()]
    assert any("no longer allowed" in summary for summary in summaries)


async def test_a_re_read_that_fails_ends_failed_not_changed() -> None:
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    desk.found = ToolStatus.FAILED
    await desk.answer(MUM)
    await settle()
    assert desk.ran == []
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end == ApprovalEnd("failed", MUM)
    summaries = [line.summary for line in desk.home.action_log().lines()]
    assert any("could not be read again" in summary for summary in summaries)


async def test_jarvis_stopping_during_the_re_read_still_tells_the_phones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jarvis.services.tool_hub import registry as registry_module

    monkeypatch.setattr(registry_module, "HALT_WAIT_S", 0.01)
    desk = Desk(phones=Phones())
    desk.find_gate = asyncio.Event()
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    await desk.answer(MUM)  # the re-read now waits
    await desk.tools.aclose()  # cuts it after its wait
    await settle()
    assert desk.ran == []
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end == ApprovalEnd("failed", MUM)
    (result,) = desk.results
    assert result.outcome.speech == t("tool.failed", "fr")


@pytest.mark.parametrize("spins", [0, 1])  # later, the call has started: cut or done
async def test_stop_everything_as_the_re_read_ends_is_told_stopped(spins: int) -> None:
    # The read done, its caller not yet on: a halt then cuts nothing, yet it stopped.
    desk = Desk(phones=Phones())
    desk.find_gate = asyncio.Event()
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    await desk.answer(MUM)  # the re-read now waits
    desk.find_gate.set()
    for _ in range(spins):
        await asyncio.sleep(0)
    await desk.tools.halt(lang="fr")
    await settle()
    assert desk.ran == []
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end == ApprovalEnd("stopped", MUM)


@pytest.mark.parametrize("failure", ["log", "raises"])
async def test_a_re_read_that_cannot_be_logged_or_raises_ends_failed(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from jarvis.services.household.action_log import ActionLog
    from jarvis.services.tool_hub.audit import ActionLogError

    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    if failure == "log":
        decided = ActionLog.decided

        def unlogged(self: ActionLog, **fields: Any) -> str:
            if fields["tool"] == "shop.find":
                raise ActionLogError("the action log could not answer (OperationalError)")
            return decided(self, **fields)

        monkeypatch.setattr(ActionLog, "decided", unlogged)
    else:

        async def broken(*_: Any, **__: Any) -> Any:
            raise RuntimeError("the resolver broke")

        monkeypatch.setattr(desk.tools, "_resolve", broken)
    await desk.answer(MUM)
    await settle()
    assert desk.ran == []
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end == ApprovalEnd("failed", MUM)
    if failure == "log":
        summaries = [line.summary for line in desk.home.action_log().lines()]
        assert any("action log is unavailable" in summary for summary in summaries)


async def test_a_second_message_for_the_same_parent_reads_nothing_again() -> None:
    # Two phones of one parent show the same target, the one they are held to.
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    request = desk.phones.asked[-1]  # type: ignore[union-attr]
    first = await desk.tools.approval_text(request, MUM, "fr")
    desk.target = "bricolage"
    assert await desk.tools.approval_text(request, MUM, "en") == t(
        "list.ask_clear", "en", list="courses"
    )
    assert first == t("list.ask_clear", "fr", list="courses") and desk.read_by == [MUM]


async def test_an_answer_while_the_target_is_read_keeps_nothing() -> None:
    desk = Desk(phones=Phones())
    desk.find_gate, desk.gate_from = asyncio.Event(), 1
    await desk.ask(DROP)
    request = desk.phones.asked[-1]  # type: ignore[union-attr]
    reading = asyncio.ensure_future(desk.tools.approval_text(request, MUM, "fr"))
    await settle()
    await desk.answer(DAD, allow=False)
    desk.find_gate.set()
    assert await reading == t("approval.action", "fr", tool="shop.drop")


@pytest.mark.parametrize(("pressed", "runs"), [(DAD, True), (MUM, False)])
async def test_each_parent_is_held_to_the_target_their_own_message_showed(
    pressed: str, runs: bool
) -> None:
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    request = desk.phones.asked[-1]  # type: ignore[union-attr]
    await desk.tools.approval_text(request, MUM, "fr")  # "courses"
    desk.target = "bricolage"
    await desk.tools.approval_text(request, DAD, "fr")  # "bricolage", as now
    await desk.answer(pressed)
    await settle()
    assert (desk.ran == [{"list": "la liste"}]) is runs
    ((_, end),) = desk.phones.closed  # type: ignore[union-attr]
    assert end.status == ("allowed" if runs else "changed") and end.by == pressed


async def test_an_unchanged_target_runs_at_allow() -> None:
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    await desk.answer(MUM)
    await settle()  # the re-read adds steps before the phones are told
    assert desk.ran == [{"list": "la liste"}]
    assert desk.phones.closed[-1][1].status == "allowed"  # type: ignore[union-attr]


async def test_a_parent_who_saw_no_target_is_held_to_none() -> None:
    # Another parent read it; the one who pressed saw the general sentence (no read).
    desk = Desk(phones=Phones())
    await desk.ask(DROP)
    await desk.tools.approval_text(desk.phones.asked[-1], MUM, "fr")  # type: ignore[union-attr]
    desk.target = "bricolage"
    await desk.answer(DAD)
    assert desk.ran == [{"list": "la liste"}]  # what DAD allowed named the tool only
    assert desk.read_by == [MUM]


@pytest.mark.parametrize(("role", "runs"), [("guest", False), ("teen", True)])
async def test_an_allow_after_the_requester_s_own_role_changed_runs_what_policy_now_allows(
    role: Role, runs: bool
) -> None:
    desk = Desk(phones=Phones())
    await desk.ask()
    desk.roles[KID] = role  # the requester's profile changed meanwhile, not the cell
    answered = await desk.answer(MUM)
    assert answered.accepted
    assert desk.ran == ([{"item": "bonbons"}] if runs else [])
    (result,) = desk.results
    assert result.outcome.status is (ToolStatus.DONE if runs else ToolStatus.FAILED)
