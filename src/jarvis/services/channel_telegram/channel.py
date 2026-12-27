"""The Telegram channel in the Jarvis process (ticket M3-08, ADR 0021): it long-polls
the household's private bot: it links accounts (`/link <code>`) and hands the parents'
presses on "Allow" and "Deny" to their approvals (`approvals.TelegramApprover`, PR 5).

What is logged: the error's type, never a payload, a Telegram id, a name or a code. A
slow or failing Telegram never reaches the voice: the channel is a task of its own and
retries with a growing delay. The household database is written through a thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

from sqlalchemy.exc import SQLAlchemyError

from jarvis.services.channel_telegram.approvals import CHANNEL, TelegramApprover
from jarvis.services.channel_telegram.bot import BotApi, BotError, Button
from jarvis.services.household.store import Household, Profile, link_code_words
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

ACCOUNT_WRONG_MAX = 5  # wrong codes from one account before it is ignored
IGNORED_S = 3600.0  # how long such an account is ignored
PRIVATE_EVERY_S = 3600.0  # a stranger is told the bot is private, or how to link, this often
LINK_WAIT_MS = 2000  # how long a link waits for the database's write lock
RETRY_S = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)  # after a failed poll, growing
# A poll that comes back empty sooner than this waits the rest before the next one: a
# long poll should hold, and a server that answers at once must not make the loop spin.
EMPTY_POLL_S = 1.0
# In the first batch after the start (the backlog), a message dated this much before
# the start was sent before it: the last batch before a restart comes back unconfirmed,
# and is not handled twice. Once the first read has succeeded, messages are never
# compared with the local clock.
START_MARGIN_S = 5.0
BATCH_MAX = 100  # Telegram's most updates in one answer: a full one, more may wait
ACCOUNTS_MAX = 1000  # above this many accounts remembered, the expired ones are dropped
PARENTS_EVERY_S = 30.0  # the parents who can be asked are read again this often


class Bot(Protocol):
    async def get_updates(self, offset: int, *, wait: bool = True) -> list[dict[str, Any]]: ...

    async def send_message(
        self, chat_id: int, text: str, buttons: list[Button] | None = None
    ) -> int: ...

    async def answer_callback(self, callback_id: str, text: str | None = None) -> None: ...


class TelegramChannel:
    """Reads the bot's updates and answers them. `lang`: the household's first language,
    for accounts no profile is linked to."""

    def __init__(
        self,
        bot: Bot,
        household: Household,
        *,
        lang: str,
        approver: TelegramApprover | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.approver = approver
        self._bot = bot
        self._household = household
        self._lang = lang
        self._clock = clock
        self._started = wall()  # Telegram dates messages in Unix seconds
        self._backlog = True  # until the first batch is read
        self._offset = 0
        self._parents_at = float("-inf")  # when the parents are read again
        # Per account, in memory (ADR 0021): wrong codes (and since when), until when it
        # is ignored, and until when it is not told again that the bot is private.
        self._wrong: dict[str, tuple[int, float]] = {}
        self._ignored: dict[str, float] = {}
        self._told_private: dict[str, float] = {}
        self._told_usage: dict[str, float] = {}

    async def run(self) -> None:
        """Poll until cancelled; never raises otherwise."""
        failures = 0
        while True:
            started = self._clock()
            if self.approver is not None and started >= self._parents_at:
                self._parents_at = started + PARENTS_EVERY_S  # a role changed meanwhile
                await self.approver.refresh()
            try:
                # The backlog without waiting: a message sent during a long poll is live.
                updates = await self._bot.get_updates(self._offset, wait=not self._backlog)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # BotError, or a closed client: never deaf for good
                log.warning("telegram: polling failed (%s)", _kind(exc))
                await asyncio.sleep(RETRY_S[min(failures, len(RETRY_S) - 1)])
                failures += 1
                continue
            failures = 0
            confirmed = False
            for update in updates:
                update_id = update.get("update_id") if isinstance(update, dict) else None
                if not isinstance(update_id, int):
                    continue  # never confirmed: handled, it would come back each second
                # Telegram's next id, as given: after a quiet week it may start lower.
                self._offset, confirmed = update_id + 1, True
                try:
                    await self._handle(update)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # one update never stops the channel
                    log.warning("telegram: an update could not be handled (%s)", type(exc).__name__)
            # What comes next is live, unless Telegram had more waiting than it gave.
            self._backlog = self._backlog and len(updates) >= BATCH_MAX
            self._forget_expired()
            if not confirmed:  # nothing new, or nothing it can confirm: never a busy loop
                await asyncio.sleep(max(0.0, EMPTY_POLL_S - (self._clock() - started)))

    def _forget_expired(self) -> None:
        """Many accounts writing never grow the memory without end (ADR 0021)."""
        now = self._clock()
        for until_map in (self._ignored, self._told_private, self._told_usage):
            if len(until_map) > ACCOUNTS_MAX:
                for account in [key for key, until in until_map.items() if until <= now]:
                    del until_map[account]
        if len(self._wrong) > ACCOUNTS_MAX:
            for account in [
                key for key, (_, since) in self._wrong.items() if now - since > IGNORED_S
            ]:
                del self._wrong[account]

    async def _handle(self, update: dict[str, Any]) -> None:
        message, pressed = update.get("message"), update.get("callback_query")
        if isinstance(message, dict):
            await self._message(message)
        elif isinstance(pressed, dict):
            await self._pressed(pressed)

    async def _pressed(self, pressed: dict[str, Any]) -> None:
        """A button under an approval's message: never ignored for wrong codes (a parent
        who mistyped a code still answers); the registry checks who pressed."""
        callback_id, sender, data = pressed.get("id"), pressed.get("from"), pressed.get("data")
        if not isinstance(callback_id, str):
            return
        if not isinstance(sender, dict) or not isinstance(sender.get("id"), int):
            return
        if self.approver is None:
            await self._bot.answer_callback(callback_id, t("telegram.pressed_gone", self._lang))
            return
        account = str(sender["id"])
        await self.approver.pressed(callback_id, account, data if isinstance(data, str) else "")

    async def _message(self, message: dict[str, Any]) -> None:
        chat, sender = message.get("chat"), message.get("from")
        if not isinstance(chat, dict) or chat.get("type") != "private":
            return  # a group the bot was added to: nobody there is answered
        if not isinstance(sender, dict) or not isinstance(sender.get("id"), int):
            return
        date = message.get("date")
        old = isinstance(date, int | float) and date < self._started - START_MARGIN_S
        if self._backlog and old:  # handled then, or sent while Jarvis was stopped
            log.info("telegram: a message from before the start was skipped")
            return
        chat_id, account = int(chat["id"]), str(sender["id"])
        now = self._clock()
        until = self._ignored.get(account)
        if until is not None:
            if now < until:
                return
            del self._ignored[account]
        text = message.get("text")
        words = text.split(maxsplit=1) if isinstance(text, str) else []
        if words and words[0].split("@")[0] == "/link":
            await self._link(chat_id, account, words[1] if len(words) > 1 else "")
            return
        profile_id = await asyncio.to_thread(self._household.linked, CHANNEL, account)
        if profile_id is not None:
            found = await asyncio.to_thread(self._household.find, profile_id)
            await self._bot.send_message(chat_id, t("telegram.not_yet", self._lang_of(found)))
        elif now >= self._told_private.get(account, float("-inf")):
            # Once an hour per stranger: a flood never makes the bot send without end.
            self._told_private[account] = now + PRIVATE_EVERY_S
            await self._bot.send_message(chat_id, t("telegram.private", self._lang))

    async def _link(self, chat_id: int, account: str, words: str) -> None:
        code = link_code_words(words)
        if code is None:  # not a try at a code: counted by neither count
            now = self._clock()
            if now >= self._told_usage.get(account, float("-inf")):  # never a flood
                self._told_usage[account] = now + PRIVATE_EVERY_S
                await self._bot.send_message(chat_id, t("telegram.link_usage", self._lang))
            return
        try:
            profile_id = await asyncio.to_thread(
                self._household.use_link_code, code, CHANNEL, account, wait_ms=LINK_WAIT_MS
            )
        except (SQLAlchemyError, sqlite3.Error) as exc:
            log.warning("telegram: a link could not be written (%s)", type(exc).__name__)
            await self._bot.send_message(chat_id, t("telegram.link_failed", self._lang))
            return
        if profile_id is None:
            now = self._clock()
            wrong, since = self._wrong.get(account, (0, now))
            if now - since > IGNORED_S:  # wrong codes of another hour: forgotten
                wrong, since = 0, now
            if wrong + 1 >= ACCOUNT_WRONG_MAX:
                self._ignored[account] = now + IGNORED_S
                self._wrong.pop(account, None)
            else:
                self._wrong[account] = (wrong + 1, since)
            await self._bot.send_message(chat_id, t("telegram.link_wrong", self._lang))
            return
        self._wrong.pop(account, None)
        if self.approver is not None:  # a parent linked now can be asked now
            await self.approver.refresh()
        found = await asyncio.to_thread(self._household.find, profile_id)
        name = found.name if found is not None and found.name else ""
        await self._bot.send_message(chat_id, t("telegram.linked", self._lang_of(found), name=name))

    def _lang_of(self, found: Profile | None) -> str:
        return found.lang if found is not None else self._lang


@contextlib.asynccontextmanager
async def telegram_channel(
    bot: BotApi, household: Household, *, lang: str
) -> AsyncIterator[TelegramChannel]:
    """The channel as a task beside Jarvis, with the parents' approvals (`approver`, for
    the registry), until the block ends; the client is closed."""
    approver = TelegramApprover(bot, household, lang=lang)
    channel = TelegramChannel(bot, household, lang=lang, approver=approver)
    task = asyncio.create_task(channel.run(), name="telegram")
    try:
        yield channel
    finally:
        task.cancel()
        try:
            await asyncio.gather(task, return_exceptions=True)
        finally:  # closed even when the shutdown is itself cancelled
            await bot.aclose()


def _kind(exc: Exception) -> str:
    """What failed, never a text that may hold the token: `BotError` carries only it."""
    return str(exc) if isinstance(exc, BotError) else type(exc).__name__
