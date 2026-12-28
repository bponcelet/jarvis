"""A parent's approval on Telegram (ticket M3-08, PR 5; ADR 0021): each linked parent gets
the call restated from the locales with "Allow" and "Deny"; the first valid press
decides, checked as it arrives; every parent's message then says how it ended and who
answered. A real registry and household, a fake Bot API."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.exc import OperationalError

from jarvis.services.channel_telegram import approvals as approvals_module
from jarvis.services.channel_telegram import channel as channel_module
from jarvis.services.channel_telegram.approvals import ALLOW, DENY, TelegramApprover
from jarvis.services.channel_telegram.bot import BotApi, BotError, Button
from jarvis.services.channel_telegram.channel import TelegramChannel, telegram_channel
from jarvis.services.household.store import Household, Profile
from jarvis.services.policy.policy import Overrides, Policy
from jarvis.services.tool_hub.approvals import ApprovalResult
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import Decision, ToolStatus
from jarvis.shared.i18n import t

MANIFEST = {
    "id": "shop", "version": "0.1.0", "scope": "household", "transport": "in-process",
    "entry": "x:y", "capability": {"fr": "gérer les listes", "en": "run the lists"},
    "tools": [
        {"name": "shop.add", "description": "Add an item.", "category": "lists",
         "side_effect": "reversible", "ask": "list.ask_add",
         "parameters": {"type": "object",
                        "properties": {"list": {"type": "string"}, "item": {"type": "string"}},
                        "required": ["list", "item"]}},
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
ADD = ToolCallRequest(id="a1", name="shop_add", arguments={"list": "courses", "item": "bonbons"})
DROP = ToolCallRequest(id="d1", name="shop_drop", arguments={"list": "la liste"})
ALPHA, BETA, TEEN, STRANGER = "111", "222", "333", "999"
_FOLDER: list[Path] = []  # the test's own folder: a database file, as Jarvis has


@pytest.fixture(autouse=True)
def _folder(tmp_path: Path) -> Iterator[None]:
    # SQLite in memory is one connection, shared: two threads at once would trip on it.
    _FOLDER[:] = [tmp_path]
    yield
    _FOLDER.clear()


class Bot:
    """The Bot API as the approvals see it: messages sent, edited, presses answered."""

    def __init__(self) -> None:
        self.sent: list[tuple[int, str, list[Button]]] = []
        self.edits: list[tuple[int, int, str]] = []
        self.answers: list[tuple[str, str | None]] = []
        self.batches: list[list[dict[str, Any]]] = []
        self.failing: set[int] = set()
        self.gate: asyncio.Event | None = None  # set: a message waits for it

    async def get_updates(self, offset: int, *, wait: bool = True) -> list[dict[str, Any]]:
        while not self.batches:  # a long poll with nothing new yet
            await asyncio.sleep(0.005)
        return self.batches.pop(0)

    async def send_message(
        self, chat_id: int, text: str, buttons: list[Button] | None = None
    ) -> int:
        if self.gate is not None:
            await self.gate.wait()
        if chat_id in self.failing:
            raise BotError("HTTP 403")
        self.sent.append((chat_id, text, list(buttons or [])))
        return 100 + len(self.sent)

    async def answer_callback(self, callback_id: str, text: str | None = None) -> None:
        self.answers.append((callback_id, text))

    async def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        self.edits.append((chat_id, message_id, text))


class House:
    """A household (a child, two parents in two languages, a teen), each grown-up's
    account linked; the shop's `lists` asks a parent's approval for the child."""

    def __init__(self, *, approval_s: float = 600.0, api: Any = None) -> None:
        self.home, _ = Household.open(f"sqlite:///{_FOLDER[0] / 'household.db'}")
        self.kid = self.home.add("Iota", "child", "fr")
        self.alpha = self.home.add("Alpha", "parent", "fr")
        self.beta = self.home.add("Beta", "parent", "en")
        self.teen = self.home.add("Gamma", "teen", "fr")
        for profile, account in ((self.alpha, ALPHA), (self.beta, BETA), (self.teen, TEEN)):
            self.link(profile, account)
        self.cells = {("child", "lists"): Decision.NEEDS_APPROVAL}
        policy = Policy(
            roles=self.home.roles(), overrides=lambda: Overrides(roles=dict(self.cells))
        )
        self.ran: list[dict[str, Any]] = []
        self.results: list[ApprovalResult] = []
        self.target = "courses"  # the list "la liste" names (shop.find)
        self.read_by: list[str | None] = []
        self.reading = self.most_at_once = 0  # reads under way, and the most at once

        async def add(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.ran.append(arguments)
            return ToolOutcome(ToolStatus.DONE, "added", speech="C'est noté.")

        async def find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.read_by.append(context.profile_id)
            self.reading += 1
            self.most_at_once = max(self.most_at_once, self.reading)
            await asyncio.sleep(0.01)
            self.reading -= 1
            return ToolOutcome(ToolStatus.DONE, "found", data={"list": self.target})

        async def drop(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
            self.ran.append(arguments)
            return ToolOutcome(ToolStatus.DONE, "dropped", speech="C'est vidé.")

        async def told(result: ApprovalResult) -> None:
            self.results.append(result)

        self.tools = ToolRegistry(
            policy,
            [
                (
                    PluginManifest.model_validate(MANIFEST),
                    {"shop.add": add, "shop.drop": drop, "shop.find": find},
                )
            ],
            action_log=self.home.action_log(),
            approval_s=approval_s,
        )
        self.bot = Bot()
        sender = self.bot if api is None else api  # `BotApi` over a fake transport
        self.approver = TelegramApprover(sender, self.home, lang="fr")
        self.tools.approver = self.approver
        self.approver.registry = self.tools
        self.tools.on_approval_result = told
        self.channel = TelegramChannel(sender, self.home, lang="fr", approver=self.approver)

    def link(self, profile: Profile, account: str) -> None:
        code = self.home.link_code(profile.id).code
        assert self.home.use_link_code(code, "telegram", account) == profile.id

    async def ask(
        self, profile_id: str | None = None, request: ToolCallRequest = ADD
    ) -> ToolOutcome:
        await self.approver.refresh()
        _, outcome = await self.tools.run(
            request,
            conversation_id="c",
            profile_id=profile_id or self.kid.id,
            lang="fr",
            role=None,
        )
        return outcome

    def approval_id(self) -> str:
        (approval,) = self.home.action_log().approvals()
        return approval.id

    def statuses(self) -> list[str]:
        return [row.status for row in self.home.action_log().approvals()]

    async def press(self, account: str, data: str, callback_id: str = "cq1") -> None:
        before = len(self.bot.answers)
        await self.channel._handle(press(account, data, callback_id))
        await until(lambda: len(self.bot.answers) > before)


def press(account: str, data: str, callback_id: str = "cq1") -> dict[str, Any]:
    return {
        "update_id": 1,
        "callback_query": {
            "id": callback_id,
            "from": {"id": int(account), "first_name": "X"},
            "message": {"message_id": 101, "chat": {"id": int(account), "type": "private"}},
            "data": data,
        },
    }


async def until(condition: Callable[[], bool], seconds: float = 3.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.005)


def ending(key: str, lang: str, **values: str) -> str:
    return t(f"telegram.ended_{key}", lang, **values)


async def test_each_linked_parent_is_asked_and_the_buttons_carry_only_the_approval() -> None:
    house = House()
    outcome = await house.ask()
    assert outcome.speech == t("approval.asked", "fr")
    await until(lambda: len(house.bot.sent) == 2)
    approval_id = house.approval_id()
    by_chat = {chat: (text, buttons) for chat, text, buttons in house.bot.sent}
    assert set(by_chat) == {int(ALPHA), int(BETA)}  # never the teen's account
    for chat, lang in ((int(ALPHA), "fr"), (int(BETA), "en")):
        text, buttons = by_chat[chat]
        action = t("list.ask_add", lang, list="courses", item="bonbons")
        assert text == t("telegram.approval_ask", lang, who="Iota", action=action)
        assert buttons == [
            Button(t("telegram.allow", lang), ALLOW + approval_id),
            Button(t("telegram.deny", lang), DENY + approval_id),
        ]
        assert all(len(button.data.encode()) <= 64 for button in buttons)


async def test_allow_runs_it_once_and_every_parent_s_message_says_who_answered() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    assert house.ran == [{"list": "courses", "item": "bonbons"}]
    assert house.bot.answers == [("cq1", t("telegram.pressed_allowed", "fr"))]
    asked = {chat: text for chat, text, _ in house.bot.sent}
    edits = {chat: text for chat, _, text in house.bot.edits}
    assert edits[int(ALPHA)].endswith(ending("done", "fr", by="Alpha"))
    assert edits[int(BETA)].endswith(ending("done", "en", by="Alpha"))
    assert edits[int(BETA)].startswith(asked[int(BETA)])  # the request stays readable
    assert sorted(message_id for _, message_id, _ in house.bot.edits) == [101, 102]
    (result,) = house.results
    assert result.status == "allowed" and house.statuses() == ["allowed"]


async def test_each_parent_s_message_shows_the_target_read_as_their_own_read() -> None:
    # PR 5b, rule 3: the read is each parent's, in their language, logged as theirs.
    house = House()
    await house.ask(request=DROP)
    await until(lambda: len(house.bot.sent) == 2)
    texts = {chat: text for chat, text, _ in house.bot.sent}
    for chat, lang in ((int(ALPHA), "fr"), (int(BETA), "en")):
        action = t("list.ask_clear", lang, list="courses")
        assert texts[chat] == t("telegram.approval_ask", lang, who="Iota", action=action)
    assert sorted(map(str, house.read_by)) == sorted([house.alpha.id, house.beta.id])
    finds = [line for line in house.home.action_log().lines() if line.tool == "shop.find"]
    reads = [line for line in finds if line.status == "done"]
    decided = [line for line in finds if line.status == "decided"]
    assert sorted((line.profile_id or "", line.summary) for line in decided) == sorted(
        [(house.alpha.id, "lists for parent"), (house.beta.id, "lists for parent")]
    )
    assert house.most_at_once == 2  # read side by side: neither waits for the other
    assert sorted(line.profile_id or "" for line in reads) == sorted(
        [house.alpha.id, house.beta.id]
    )


async def test_a_parent_with_two_phones_is_read_once_and_both_show_it() -> None:
    house = House()
    house.link(house.alpha, "444")
    await house.ask(request=DROP)
    await until(lambda: len(house.bot.sent) == 3)
    texts = {chat: text for chat, text, _ in house.bot.sent}
    assert texts[int(ALPHA)] == texts[444]
    assert sorted(map(str, house.read_by)) == sorted([house.alpha.id, house.beta.id])


async def test_a_read_cut_by_something_else_never_stops_the_other_parents() -> None:
    house = House()
    real = house.tools.approval_text

    async def cut(request: Any, profile_id: str, lang: str) -> str:
        if profile_id == house.alpha.id:
            raise asyncio.CancelledError  # a plugin host closing, not the request
        return await real(request, profile_id, lang)

    house.tools.approval_text = cut  # type: ignore[method-assign]
    await house.ask(request=DROP)
    await until(lambda: len(house.bot.sent) == 2)
    texts = {chat: text for chat, text, _ in house.bot.sent}
    general = t("approval.action", "fr", tool="shop.drop")
    assert texts[int(ALPHA)] == t("telegram.approval_ask", "fr", who="Iota", action=general)
    action = t("list.ask_clear", "en", list="courses")
    assert texts[int(BETA)] == t("telegram.approval_ask", "en", who="Iota", action=action)


async def test_a_target_changed_since_the_message_runs_nothing_and_every_phone_says_so() -> None:
    house = House()
    await house.ask(request=DROP)
    await until(lambda: len(house.bot.sent) == 2)
    house.target = "bricolage"
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    assert house.ran == []
    edits = {chat: text for chat, _, text in house.bot.edits}
    assert edits[int(ALPHA)].endswith(ending("changed", "fr", by="Alpha"))
    assert edits[int(BETA)].endswith(ending("changed", "en", by="Alpha"))
    (result,) = house.results
    assert result.outcome.speech == t("confirm.changed", "fr")


async def test_a_registry_error_on_a_message_falls_back_to_the_general_sentence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    house = House()

    async def broken(*_: Any) -> str:
        raise RuntimeError("the database is gone")

    house.tools.approval_text = broken  # type: ignore[method-assign]
    await house.ask(request=DROP)
    await until(lambda: len(house.bot.sent) == 2)
    texts = {chat: text for chat, text, _ in house.bot.sent}
    action = t("approval.action", "fr", tool="shop.drop")
    assert texts[int(ALPHA)] == t("telegram.approval_ask", "fr", who="Iota", action=action)
    assert "RuntimeError" in caplog.text and "the database is gone" not in caplog.text


async def test_deny_runs_nothing_and_says_who_said_no() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.press(BETA, DENY + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    assert house.ran == [] and house.statuses() == ["denied"]
    assert house.bot.answers == [("cq1", t("telegram.pressed_denied", "en"))]
    edits = {chat: text for chat, _, text in house.bot.edits}
    assert edits[int(ALPHA)].endswith(ending("denied", "fr", by="Beta"))
    assert house.results[0].status == "denied"


async def test_with_no_press_in_time_it_is_denied_and_the_messages_say_so() -> None:
    house = House(approval_s=0.05)
    await house.ask()
    await until(lambda: len(house.bot.edits) == 2)
    assert house.ran == [] and house.statuses() == ["expired"]
    edits = {chat: text for chat, _, text in house.bot.edits}
    assert edits[int(ALPHA)].endswith(ending("expired", "fr"))
    assert edits[int(BETA)].endswith(ending("expired", "en"))
    await house.press(ALPHA, ALLOW + house.approval_id())
    assert house.bot.answers[-1] == ("cq1", t("telegram.pressed_gone", "fr"))
    assert house.ran == []


async def test_of_two_parents_the_first_press_decides() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.press(ALPHA, ALLOW + house.approval_id(), "cq1")
    await house.press(BETA, DENY + house.approval_id(), "cq2")
    await until(lambda: len(house.bot.edits) == 2)
    assert house.ran == [{"list": "courses", "item": "bonbons"}]
    assert house.bot.answers[-1] == ("cq2", t("telegram.pressed_gone", "en"))
    assert house.statuses() == ["allowed"]


@pytest.mark.parametrize("account", [STRANGER, TEEN])
async def test_a_press_from_no_parent_is_refused_and_the_approval_still_waits(
    account: str,
) -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.press(account, ALLOW + house.approval_id())
    assert house.bot.answers == [("cq1", t("telegram.pressed_not_parent", "fr"))]
    assert house.ran == [] and house.statuses() == ["pending"] and house.bot.edits == []
    await house.press(ALPHA, ALLOW + house.approval_id(), "cq2")
    await until(lambda: len(house.ran) == 1)


async def test_a_parent_who_is_no_longer_one_is_refused() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    house.home.set_role(house.alpha.id, "adult")
    await house.press(ALPHA, ALLOW + house.approval_id())
    assert house.bot.answers == [("cq1", t("telegram.pressed_not_parent", "fr"))]
    assert house.ran == []


async def test_a_press_after_stop_everything_is_refused() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.tools.halt(lang="fr")
    await until(lambda: len(house.bot.edits) == 2)
    assert all(text.endswith(ending("stopped", lang)) for (_, _, text), lang in
               zip(sorted(house.bot.edits), ("fr", "en"), strict=True))  # fmt: skip
    await house.press(ALPHA, ALLOW + house.approval_id())
    assert house.bot.answers == [("cq1", t("telegram.pressed_gone", "fr"))]
    assert house.ran == []


async def test_an_allow_after_the_requester_s_cell_closed_runs_nothing_and_says_so() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    house.cells[("child", "lists")] = Decision.DENIED  # `policy` decides again at run
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    assert house.ran == []
    edits = {chat: text for chat, _, text in house.bot.edits}
    assert edits[int(ALPHA)].endswith(ending("failed", "fr", by="Alpha"))
    assert house.results[0].outcome.status is ToolStatus.FAILED


async def test_a_parent_may_approve_their_own_request() -> None:
    house = House()
    house.cells[("parent", "lists")] = Decision.NEEDS_APPROVAL
    await house.ask(house.alpha.id)
    await until(lambda: len(house.bot.sent) == 2)
    action = t("list.ask_add", "fr", list="courses", item="bonbons")
    asked = {chat: text for chat, text, _ in house.bot.sent}
    assert asked[int(ALPHA)] == t("telegram.approval_ask", "fr", who="Alpha", action=action)
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.ran) == 1)


async def test_each_request_reads_the_parents_again() -> None:
    # The parents lost their role from the keyboard since the channel last read them:
    # that request reaches nobody, and the next one is told no parent can be asked.
    house = House()
    await house.approver.refresh()
    house.home.set_role(house.alpha.id, "adult")
    house.home.set_role(house.beta.id, "adult")
    _, outcome = await house.tools.run(
        ADD, conversation_id="c", profile_id=house.kid.id, lang="fr", role=None
    )
    assert outcome.speech == t("approval.asked", "fr")
    await until(lambda: not house.approver.reachable())
    assert house.bot.sent == []
    _, outcome = await house.tools.run(
        ToolCallRequest(id="a2", name=ADD.name, arguments=ADD.arguments),
        conversation_id="c",
        profile_id=house.kid.id,
        lang="fr",
        role=None,
    )
    assert outcome.speech == t("approval.nobody", "fr")


async def test_with_no_linked_parent_nothing_waits() -> None:
    house = House()
    house.home.unlink(house.alpha.id, "telegram")
    house.home.unlink(house.beta.id, "telegram")
    outcome = await house.ask()
    assert outcome.speech == t("approval.nobody", "fr")
    assert house.bot.sent == [] and house.statuses() == []


async def test_a_phone_that_fails_never_stops_the_others_and_is_logged_by_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    house = House()
    house.bot.failing.add(int(ALPHA))
    await house.ask()
    await until(lambda: len(house.bot.sent) == 1)
    assert house.bot.sent[0][0] == int(BETA)
    await house.press(BETA, ALLOW + house.approval_id())
    await until(lambda: len(house.bot.edits) == 1)  # only the message that was sent
    assert "telegram: an approval could not be sent (BotError)" in caplog.text
    assert ALPHA not in caplog.text


async def test_an_approval_that_ends_while_it_is_sent_is_edited_once_sent() -> None:
    house = House()
    house.bot.gate = asyncio.Event()
    await house.ask()
    await asyncio.sleep(0.05)
    await house.tools.halt(lang="fr")
    await asyncio.sleep(0.05)
    assert house.bot.sent == [] and house.bot.edits == []
    house.bot.gate.set()
    await until(lambda: len(house.bot.edits) == 2)
    assert all(text.endswith(ending("stopped", lang)) for (_, _, text), lang in
               zip(sorted(house.bot.edits), ("fr", "en"), strict=True))  # fmt: skip
    assert house.approver._sent == {} and house.approver._ended == {}  # nothing kept


async def test_every_message_kept_for_an_approval_goes_when_it_ends() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    assert list(house.approver._sent) == [house.approval_id()]
    await house.press(BETA, DENY + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    assert house.approver._sent == {}


@pytest.mark.parametrize("data", ["x:{id}", "{id}", "a:apv_unknown", "", "a:"])
async def test_a_press_that_is_none_of_ours_is_answered_and_changes_nothing(data: str) -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.press(ALPHA, data.format(id=house.approval_id()))
    assert house.bot.answers == [("cq1", t("telegram.pressed_gone", "fr"))]
    assert house.ran == [] and house.statuses() == ["pending"]


async def test_a_parent_ignored_for_wrong_codes_can_still_press() -> None:
    # Review of PR 101: an account ignored for an hour still answers its approvals.
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    house.channel._ignored[ALPHA] = time.monotonic() + 3600
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.ran) == 1)


async def test_a_press_comes_through_the_polling_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(channel_module, "EMPTY_POLL_S", 0.001)
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    house.bot.batches = [[], [press(ALPHA, ALLOW + house.approval_id())]]
    task = asyncio.create_task(house.channel.run())
    try:
        await until(lambda: len(house.ran) == 1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_the_parents_are_read_again_after_a_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(channel_module, "EMPTY_POLL_S", 0.001)
    home, _ = Household.open("sqlite:///:memory:")
    camille = home.add("Camille", "parent", "fr")
    bot = Bot()
    approver = TelegramApprover(bot, home, lang="fr")
    channel = TelegramChannel(bot, home, lang="fr", approver=approver)
    code = home.link_code(camille.id).code
    message = {"date": int(time.time()), "message_id": 1, "text": f"/link {code}",
               "from": {"id": 555}, "chat": {"id": 555, "type": "private"}}  # fmt: skip
    bot.batches = [[], [{"update_id": 2, "message": message}]]
    task = asyncio.create_task(channel.run())
    try:
        await until(approver.reachable)  # nothing else reads them in this test
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_the_parents_are_read_now_and_then_whatever_the_polling_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review of PR 102: beside the polling, so a long poll never delays it.
    monkeypatch.setattr(approvals_module, "PARENTS_EVERY_S", 0.01)
    house = House()
    assert not house.approver.reachable()
    tasks = [asyncio.create_task(house.channel.run()), asyncio.create_task(house.approver.watch())]
    try:
        await until(house.approver.reachable)  # at once
        house.home.set_role(house.alpha.id, "adult")
        house.home.set_role(house.beta.id, "adult")  # a role changed from the keyboard
        await until(lambda: not house.approver.reachable())
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_a_busy_database_at_a_request_asks_the_parents_last_read(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Review of PR 102: the requester was told a parent was asked.
    house = House()
    await house.approver.refresh()

    def busy(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("SELECT", {}, sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(house.home, "parent_accounts", busy)
    _, outcome = await house.tools.run(
        ADD, conversation_id="c", profile_id=house.kid.id, lang="fr", role=None
    )
    assert outcome.speech == t("approval.asked", "fr")
    await until(lambda: len(house.bot.sent) == 2)
    someone = t("telegram.someone", "fr")
    assert dict((chat, text) for chat, text, _ in house.bot.sent)[int(ALPHA)].startswith(someone)
    assert "telegram: an approval went to the parents last read (OperationalError)" in caplog.text


async def test_a_busy_database_at_the_end_still_tells_every_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)

    def busy(profile_id: str | None) -> str | None:  # the parent who answered, unreadable
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(house.approver, "_name_of", busy)
    await house.press(ALPHA, DENY + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    edits = {chat: text for chat, _, text in house.bot.edits}
    assert edits[int(ALPHA)].endswith(ending("denied", "fr", by=t("telegram.a_parent", "fr")))
    assert edits[int(BETA)].endswith(ending("denied", "en", by=t("telegram.a_parent", "en")))


async def test_the_database_is_never_read_on_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    house = House()
    loop_thread = threading.current_thread()
    on_loop: list[str] = []
    for name in ("find", "linked", "parent_accounts"):
        real = getattr(house.home, name)

        def watched(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            if threading.current_thread() is loop_thread:
                on_loop.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(house.home, name, watched)
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    assert on_loop == []


async def test_no_id_name_or_request_reaches_the_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    await house.press(STRANGER, ALLOW + house.approval_id(), "cq0")
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    for private in (ALPHA, BETA, STRANGER, "Alpha", "Beta", "Iota", "bonbons", "courses"):
        assert private not in caplog.text
    assert "telegram: an approval asked of 2 phone(s)" in caplog.text


async def test_the_channel_comes_with_its_approvals() -> None:
    home, _ = Household.open("sqlite:///:memory:")

    class Closing(Bot):
        async def aclose(self) -> None:
            pass

    camille = home.add("Camille", "parent", "fr")
    assert home.use_link_code(home.link_code(camille.id).code, "telegram", ALPHA) == camille.id
    async with telegram_channel(Closing(), home, lang="fr") as channel:  # type: ignore[arg-type]
        assert isinstance(channel.approver, TelegramApprover)
        await until(channel.approver.reachable)  # the parents are read beside the polling


async def test_an_error_while_reading_the_parents_never_stops_the_reading(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Re-review of PR 102: an error other than the database's would end the task silently.
    monkeypatch.setattr(approvals_module, "PARENTS_EVERY_S", 0.01)
    house = House()
    real, failures = house.home.parent_accounts, [ValueError("bug")]

    def flaky(channel: str) -> Any:
        if failures:
            raise failures.pop()
        return real(channel)

    monkeypatch.setattr(house.home, "parent_accounts", flaky)
    task = asyncio.create_task(house.approver.watch())
    try:
        await until(house.approver.reachable)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert "telegram: the parents could not be read (ValueError)" in caplog.text


async def test_an_older_read_that_ends_later_never_undoes_a_newer_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    house = House()
    real, slow = house.home.parent_accounts, threading.Event()

    def reading(channel: str) -> Any:
        if not slow.is_set():  # the first read: it saw no parent, and ends last
            slow.set()
            time.sleep(0.2)
            return []
        return real(channel)

    monkeypatch.setattr(house.home, "parent_accounts", reading)
    older = asyncio.create_task(house.approver.refresh())
    await until(slow.is_set)
    await house.approver.refresh()  # a link was just written
    await older
    assert house.approver.reachable()


async def test_an_allow_after_the_requester_became_a_guest_runs_nothing_and_says_so() -> None:
    house = House()
    await house.ask()
    await until(lambda: len(house.bot.sent) == 2)
    house.home.set_role(house.kid.id, "guest")  # read live by `policy`
    await house.press(ALPHA, ALLOW + house.approval_id())
    await until(lambda: len(house.bot.edits) == 2)
    assert house.ran == []
    edits = {chat: text for chat, _, text in house.bot.edits}
    assert edits[int(ALPHA)].endswith(ending("failed", "fr", by="Alpha"))
    assert house.results[0].outcome.status is ToolStatus.FAILED


@pytest.mark.parametrize(
    ("button", "runs", "end"), [(ALLOW, True, "done"), (DENY, False, "denied")]
)
async def test_an_approval_goes_through_the_real_client(
    button: str,
    runs: bool,
    end: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The flow above over `BotApi` itself, Telegram's HTTP answered by `httpx.MockTransport`:
    # the messages out, and the press served by `getUpdates` to the channel's own poll.
    monkeypatch.setattr(channel_module, "EMPTY_POLL_S", 0.01)
    caplog.set_level(logging.DEBUG)
    token = "42:SECRET"
    calls: list[tuple[str, dict[str, Any]]] = []
    pressing: list[dict[str, Any]] = []  # the press, served until its offset is confirmed

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[1]
        body = json.loads(request.content) if request.content else {}
        calls.append((method, body))
        if method == "getUpdates":
            served = [u for u in pressing if u["update_id"] >= body.get("offset", 0)]
            return httpx.Response(200, json={"ok": True, "result": served})
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": len(calls)}})
        return httpx.Response(200, json={"ok": True, "result": True})

    def of(method: str) -> list[dict[str, Any]]:
        return [body for called, body in calls if called == method]

    api = BotApi(token, transport=httpx.MockTransport(handler), poll_timeout_s=1)
    house = House(api=api)
    polling = asyncio.create_task(house.channel.run())
    try:
        await house.ask()
        await until(lambda: len(of("sendMessage")) == 2)
        pressing.append(press(ALPHA, button + house.approval_id()))
        await until(lambda: len(of("editMessageText")) == 2)
        await until(lambda: any(body.get("offset") == 2 for body in of("getUpdates")))
    finally:
        polling.cancel()
        await asyncio.gather(polling, return_exceptions=True)
        await api.aclose()
    assert house.ran == ([{"list": "courses", "item": "bonbons"}] if runs else [])
    # Both parents asked, the teen never; each parent's own message edited once.
    assert len(of("editMessageText")) == 2
    assert sorted(body["chat_id"] for body in of("sendMessage")) == [int(ALPHA), int(BETA)]
    edits = {body["chat_id"]: body["text"] for body in of("editMessageText")}
    assert sorted(edits) == [int(ALPHA), int(BETA)]
    assert edits[int(ALPHA)].endswith(ending(end, "fr", by="Alpha"))
    assert edits[int(BETA)].endswith(ending(end, "en", by="Alpha"))
    assert [body["callback_query_id"] for body in of("answerCallbackQuery")] == ["cq1"]
    assert house.statuses() == ["allowed" if runs else "denied"]
    assert token not in caplog.text
