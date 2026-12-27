"""The Telegram channel (ticket M3-08, PR 4b; ADR 0021): `/link <code>` links an account,
wrong codes are counted per account, other accounts get one line saying the bot is
private, and a failing network never stops it or reaches the voice."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from jarvis.services.channel_telegram import channel as channel_module
from jarvis.services.channel_telegram.bot import BotApi, BotError, Button
from jarvis.services.channel_telegram.channel import TelegramChannel, telegram_channel
from jarvis.services.household import store
from jarvis.services.household.store import Household
from jarvis.shared.i18n import t

PRIVATE, USAGE = t("telegram.private", "fr"), t("telegram.link_usage", "fr")
WRONG, NOT_YET = t("telegram.link_wrong", "fr"), t("telegram.not_yet", "fr")


class FakeBot:
    """The Bot API as the channel sees it: updates to hand out, messages sent."""

    def __init__(self, updates: list[list[dict[str, Any]]] | None = None) -> None:
        self.batches = list(updates or [])
        self.sent: list[tuple[int, str]] = []
        self.offsets: list[int] = []
        self.waits: list[bool] = []
        self.failures: list[Exception] = []

    async def get_updates(self, offset: int, *, wait: bool = True) -> list[dict[str, Any]]:
        self.offsets.append(offset)
        self.waits.append(wait)
        if self.failures:
            raise self.failures.pop(0)
        if self.batches:
            return self.batches.pop(0)
        await asyncio.sleep(3600)  # a long poll with nothing new
        return []

    async def send_message(
        self, chat_id: int, text: str, buttons: list[Button] | None = None
    ) -> int:
        self.sent.append((chat_id, text))
        return len(self.sent)

    async def answer_callback(self, callback_id: str, text: str | None = None) -> None:
        self.sent.append((0, f"answer {callback_id}: {text}"))


def message(
    update_id: int, account: int, text: str, chat_type: str = "private", date: float | None = None
) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "date": int(time.time() if date is None else date),
            "message_id": update_id,
            "from": {"id": account, "first_name": "X"},
            "chat": {"id": account, "type": chat_type},
            "text": text,
        },
    }


def home_with_code(
    monkeypatch: pytest.MonkeyPatch, role: str = "parent", url: str = "sqlite:///:memory:"
) -> tuple[Household, str]:
    home, _ = Household.open(url)
    camille = home.add("Camille", role, "fr")
    monkeypatch.setattr(store.secrets, "randbelow", lambda _: 123456)
    home.link_code(camille.id)
    return home, camille.id


async def run(channel: TelegramChannel, bot: FakeBot) -> None:
    task = asyncio.create_task(channel.run())
    for _ in range(200):
        await asyncio.sleep(0)
        if not bot.batches and not bot.failures:
            break
    for _ in range(20):
        await asyncio.sleep(0.005)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_a_right_code_links_the_account_and_says_to_whom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, camille = home_with_code(monkeypatch)
    bot = FakeBot([[message(10, 555, "/link 123456")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert home.linked("telegram", "555") == camille
    assert bot.sent == [(555, t("telegram.linked", "fr", name="Camille"))]
    assert bot.offsets[:2] == [0, 11]  # each update is confirmed once read


async def test_an_unlinked_account_hears_that_the_bot_is_private_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 777, "Bonjour"), message(2, 777, "/start"), message(3, 778, "?")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent == [(777, PRIVATE), (778, PRIVATE)]  # once per account: never a flood


async def test_a_linked_member_hears_what_the_bot_does_for_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link 123456"), message(2, 555, "Ajoute du pain")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent[-1] == (555, NOT_YET)


async def test_link_without_a_code_shows_how_and_counts_no_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, camille = home_with_code(monkeypatch)
    junk = [message(n, 555, text) for n, text in enumerate(["/link", "/link abc"] * 5, 1)]
    bot = FakeBot([junk, [message(20, 555, "/link 123456")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent[0] == (555, USAGE) and (555, USAGE) not in bot.sent[1:]  # once an hour
    assert home.linked("telegram", "555") == camille


async def test_five_wrong_codes_from_an_account_ignore_it_for_an_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, camille = home_with_code(monkeypatch)
    now = [1000.0]
    wrong = [message(n, 666, "/link 000000") for n in range(1, 6)]
    bot = FakeBot([wrong, [message(6, 666, "/link 123456"), message(7, 666, "Bonjour")]])
    channel = TelegramChannel(bot, home, lang="fr", clock=lambda: now[0])
    await run(channel, bot)
    assert bot.sent == [(666, WRONG)] * 5  # then nothing at all
    assert home.linked("telegram", "666") is None
    now[0] += 3601  # an hour later, it may try again
    bot.batches = [[message(8, 666, "/link 123456")]]
    await run(channel, bot)
    assert home.linked("telegram", "666") == camille


async def test_wrong_codes_from_another_account_do_not_ignore_this_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, camille = home_with_code(monkeypatch)
    wrong = [message(n, 666, "/link 000000") for n in range(1, 6)]
    bot = FakeBot([wrong, [message(6, 555, "/link 123456")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert home.linked("telegram", "555") == camille


async def test_a_group_chat_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link 123456", chat_type="group")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent == [] and home.linked("telegram", "555") is None


async def test_a_network_error_is_retried_later_and_logged_by_type_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(channel_module, "RETRY_S", (0.001,))
    home, camille = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link 123456")]])
    bot.failures = [BotError("ConnectError"), BotError("ReadTimeout")]
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert home.linked("telegram", "555") == camille
    assert "telegram: polling failed (ConnectError)" in caplog.text
    assert "555" not in caplog.text and "123456" not in caplog.text


async def test_an_update_that_breaks_its_handling_does_not_stop_the_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, camille = home_with_code(monkeypatch)
    broken = {"update_id": 1, "message": {"from": "not an object", "chat": 5, "text": 7}}
    bot = FakeBot([[broken, message(2, 555, "/link 123456")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert home.linked("telegram", "555") == camille


async def test_a_database_that_cannot_link_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    home, _ = home_with_code(monkeypatch)

    def locked(*args: Any, **kwargs: Any) -> str | None:
        import sqlite3

        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(home, "use_link_code", locked)
    bot = FakeBot([[message(1, 555, "/link 123456")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent == [(555, t("telegram.link_failed", "fr"))]


async def test_the_channel_runs_beside_jarvis_over_the_real_client(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    caplog.set_level(logging.DEBUG)
    # A file, as Jarvis runs: the parents' reading and the link are written from two
    # threads, which one in-memory connection cannot serve (a flaky OperationalError).
    home, camille = home_with_code(monkeypatch, url=f"sqlite:///{tmp_path / 'home.db'}")
    token = "42:SECRET"
    sent: list[dict[str, Any]] = []
    served = [False]

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[1]
        if method == "getUpdates":
            if served[0]:
                return httpx.Response(200, json={"ok": True, "result": []})
            served[0] = True
            return httpx.Response(
                200, json={"ok": True, "result": [message(1, 555, "/link 123456")]}
            )
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    api = BotApi(token, transport=httpx.MockTransport(handler), poll_timeout_s=1)
    async with telegram_channel(api, home, lang="fr"):
        for _ in range(100):
            await asyncio.sleep(0.005)
            if sent:
                break
    assert home.linked("telegram", "555") == camille
    assert sent and sent[0]["chat_id"] == 555
    assert token not in caplog.text


async def test_an_empty_poll_that_comes_back_at_once_waits_before_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[], [], []])
    task = asyncio.create_task(TelegramChannel(bot, home, lang="fr").run())
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert len(bot.offsets) == 1  # the loop does not spin on a server that answers at once


async def test_failed_polls_wait_longer_each_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(channel_module, "RETRY_S", (0.001, 5.0))
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link 123456")]])
    bot.failures = [BotError("ConnectError"), BotError("ConnectError")]
    task = asyncio.create_task(TelegramChannel(bot, home, lang="fr").run())
    await asyncio.sleep(0.1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert len(bot.offsets) == 2  # the second failure waits 5 s, not 1 ms
    assert home.linked("telegram", "555") is None


async def test_a_link_clears_the_account_s_wrong_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    home, _ = home_with_code(monkeypatch)
    beta = home.add("Beta", "teen", "fr")
    wrong = [message(n, 555, "/link 000000") for n in range(1, 5)]
    bot = FakeBot([[*wrong, message(5, 555, "/link 123456")]])
    channel = TelegramChannel(bot, home, lang="fr")
    await run(channel, bot)
    monkeypatch.setattr(store.secrets, "randbelow", lambda _: 654321)
    home.link_code(beta.id)
    bot.batches = [[message(6, 555, "/link 000000"), message(7, 555, "/link 654321")]]
    await run(channel, bot)  # one wrong code after the link: not the fifth
    assert home.linked("telegram", "555") == beta.id


async def test_the_offset_follows_telegram_even_when_its_ids_start_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review of PR 101: after a quiet week, Telegram may pick a lower update id.
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(100, 777, "a")], [message(5, 778, "b")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.offsets[:3] == [0, 101, 6]


async def test_a_batch_without_ids_does_not_make_the_loop_spin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, _ = home_with_code(monkeypatch)
    nameless = [{"message": {"text": "x"}}]
    bot = FakeBot([nameless, nameless, nameless])
    task = asyncio.create_task(TelegramChannel(bot, home, lang="fr").run())
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert len(bot.offsets) == 1


async def test_any_polling_error_is_retried_and_logged_by_type(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(channel_module, "RETRY_S", (0.001,))
    home, camille = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link 123456")]])
    bot.failures = [RuntimeError("client closed")]
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert home.linked("telegram", "555") == camille
    assert "telegram: polling failed (RuntimeError)" in caplog.text


async def test_the_database_is_never_read_on_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, _ = home_with_code(monkeypatch)
    loop_thread = threading.current_thread()
    on_loop: list[str] = []
    for name in ("find", "linked", "use_link_code"):
        real = getattr(home, name)

        def watched(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            if threading.current_thread() is loop_thread:
                on_loop.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(home, name, watched)
    bot = FakeBot([[message(1, 555, "/link 123456"), message(2, 555, "Bonjour")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent[-1] == (555, NOT_YET) and on_loop == []


async def test_a_command_on_two_lines_is_still_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    home, camille = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link\n123456")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert home.linked("telegram", "555") == camille


async def test_old_wrong_codes_are_forgotten_after_an_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    home, camille = home_with_code(monkeypatch)
    now = [1000.0]
    channel = TelegramChannel(FakeBot(), home, lang="fr", clock=lambda: now[0])
    bot = FakeBot([[message(n, 666, "/link 000000") for n in range(1, 5)]])
    channel._bot = bot
    await run(channel, bot)
    now[0] += 3601
    bot.batches = [[message(5, 666, "/link 000000"), message(6, 666, "/link 123456")]]
    await run(channel, bot)  # the fifth is the first of a new hour: not ignored
    assert home.linked("telegram", "666") == camille


async def test_a_message_from_before_the_start_is_not_handled_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review of PR 101: the last batch before a restart comes back, unconfirmed.
    home, _ = home_with_code(monkeypatch)
    old = message(1, 555, "/link 123456", date=time.time() - 120)
    bot = FakeBot([[old]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent == [] and home.linked("telegram", "555") is None


async def test_a_live_message_is_handled_whatever_the_local_clock_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Re-review of PR 101: only the first batch after the start is the backlog; a
    # server clock ahead of Telegram's never drops what comes after.
    monkeypatch.setattr(channel_module, "EMPTY_POLL_S", 0.001)
    home, camille = home_with_code(monkeypatch)
    bot = FakeBot([[], [message(1, 555, "/link 123456", date=time.time() - 120)]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert home.linked("telegram", "555") == camille


async def test_the_backlog_is_read_without_waiting_then_the_bot_long_polls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Re-review 2 of PR 101: a first poll that waited would take a live message as old.
    monkeypatch.setattr(channel_module, "EMPTY_POLL_S", 0.001)
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[], []])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.waits[:3] == [False, True, True]


async def test_a_failed_first_poll_still_reads_the_backlog_without_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Re-review 3 of PR 101: a failure is no read; what comes next is still the backlog.
    monkeypatch.setattr(channel_module, "RETRY_S", (0.001,))
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link 123456", date=time.time() - 120)]])
    bot.failures.append(BotError("HTTP 502"))
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.waits[:2] == [False, False]
    assert bot.sent == [] and home.linked("telegram", "555") is None


async def test_a_full_first_batch_leaves_the_next_one_in_the_backlog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Telegram hands out 100 updates at most: the rest of the backlog comes next.
    monkeypatch.setattr(channel_module, "EMPTY_POLL_S", 0.001)
    home, _ = home_with_code(monkeypatch)
    old = time.time() - 120
    full = [message(i, 1000 + i, "Bonjour", date=old) for i in range(1, 101)]
    bot = FakeBot([full, [message(101, 555, "/link 123456", date=old)]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert bot.sent == [] and home.linked("telegram", "555") is None
    assert bot.waits[:3] == [False, False, True]


async def test_a_message_skipped_as_old_is_logged_without_ids(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "/link 123456", date=time.time() - 120)]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    assert "telegram: a message from before the start was skipped" in caplog.text
    assert "555" not in caplog.text


async def test_an_update_without_an_id_is_never_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    home, camille = home_with_code(monkeypatch)
    nameless = message(1, 777, "Bonjour")
    del nameless["update_id"]
    bot = FakeBot([[nameless, message(2, 555, "/link 123456")]])
    await run(TelegramChannel(bot, home, lang="fr"), bot)
    # It cannot be confirmed, so it would come back each second; the next one is read.
    assert home.linked("telegram", "555") == camille
    assert all(chat != 777 for chat, _ in bot.sent)


def test_many_accounts_never_grow_the_memory_without_end(monkeypatch: pytest.MonkeyPatch) -> None:
    # Re-review 2 of PR 101: what an account is owed is dropped once it has expired.
    monkeypatch.setattr(channel_module, "ACCOUNTS_MAX", 2)
    now = [10_000.0]
    home, _ = Household.open("sqlite:///:memory:")
    channel = TelegramChannel(FakeBot(), home, lang="fr", clock=lambda: now[0])
    for until_map in (channel._ignored, channel._told_private, channel._told_usage):
        until_map.update({"1": 9_000.0, "2": 9_999.0, "3": 20_000.0})
    channel._wrong.update({"1": (1, 0.0), "2": (2, 5_000.0), "3": (1, 9_000.0)})
    channel._forget_expired()
    for until_map in (channel._ignored, channel._told_private, channel._told_usage):
        assert set(until_map) == {"3"}
    assert set(channel._wrong) == {"3"}
    channel._ignored.update({"4": 1.0})  # two: under the limit, kept as they are
    channel._forget_expired()
    assert set(channel._ignored) == {"3", "4"}


async def test_each_batch_drops_what_has_expired(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(channel_module, "ACCOUNTS_MAX", 2)
    home, _ = home_with_code(monkeypatch)
    bot = FakeBot([[message(1, 555, "Bonjour")]])
    channel = TelegramChannel(bot, home, lang="fr")
    channel._told_private.update({"1": 0.0, "2": 0.0, "3": 0.0})
    await run(channel, bot)
    assert set(channel._told_private) == {"555"}
