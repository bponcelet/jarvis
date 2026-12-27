"""The Telegram channel in the Jarvis process (ticket M3-08, ADR 0021): it long-polls
the household's private bot and, for now, links accounts (`/link <code>`). The parents'
approvals come in PR 5.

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

from jarvis.services.channel_telegram.bot import BotApi, BotError, Button
from jarvis.services.household.store import Household, link_code_words
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

CHANNEL = "telegram"  # `channel_link.channel`
ACCOUNT_WRONG_MAX = 5  # wrong codes from one account before it is ignored
IGNORED_S = 3600.0  # how long such an account is ignored
LINK_WAIT_MS = 2000  # how long a link waits for the database's write lock
RETRY_S = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)  # after a failed poll, growing
# A poll that comes back empty sooner than this waits the rest before the next one: a
# long poll should hold, and a server that answers at once must not make the loop spin.
EMPTY_POLL_S = 1.0


class Bot(Protocol):
    async def get_updates(self, offset: int) -> list[dict[str, Any]]: ...

    async def send_message(
        self, chat_id: int, text: str, buttons: list[Button] | None = None
    ) -> int: ...


class TelegramChannel:
    """Reads the bot's updates and answers them. `lang`: the household's first language,
    for accounts no profile is linked to."""

    def __init__(
        self,
        bot: Bot,
        household: Household,
        *,
        lang: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bot = bot
        self._household = household
        self._lang = lang
        self._clock = clock
        self._offset = 0
        # Per account, in memory (ADR 0021): wrong codes, and until when it is ignored.
        self._wrong: dict[str, int] = {}
        self._ignored: dict[str, float] = {}

    async def run(self) -> None:
        """Poll until cancelled; never raises otherwise."""
        failures = 0
        while True:
            started = self._clock()
            try:
                updates = await self._bot.get_updates(self._offset)
            except BotError as exc:
                log.warning("telegram: polling failed (%s)", exc)
                await asyncio.sleep(RETRY_S[min(failures, len(RETRY_S) - 1)])
                failures += 1
                continue
            failures = 0
            if not updates:
                await asyncio.sleep(max(0.0, EMPTY_POLL_S - (self._clock() - started)))
                continue
            for update in updates:
                update_id = update.get("update_id") if isinstance(update, dict) else None
                if isinstance(update_id, int):
                    self._offset = max(self._offset, update_id + 1)  # read: confirmed
                try:
                    await self._handle(update)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # one update never stops the channel
                    log.warning("telegram: an update could not be handled (%s)", type(exc).__name__)

    async def _handle(self, update: dict[str, Any]) -> None:
        message = update.get("message")
        if isinstance(message, dict):
            await self._message(message)

    async def _message(self, message: dict[str, Any]) -> None:
        chat, sender = message.get("chat"), message.get("from")
        if not isinstance(chat, dict) or chat.get("type") != "private":
            return  # a group the bot was added to: nobody there is answered
        if not isinstance(sender, dict) or not isinstance(sender.get("id"), int):
            return
        chat_id, account = int(chat["id"]), str(sender["id"])
        if self._clock() < self._ignored.get(account, float("-inf")):
            return
        text = message.get("text")
        text = text if isinstance(text, str) else ""
        command, _, rest = text.strip().partition(" ")
        if command.split("@")[0] == "/link":
            await self._link(chat_id, account, rest)
            return
        profile_id = await asyncio.to_thread(self._household.linked, CHANNEL, account)
        if profile_id is None:
            await self._bot.send_message(chat_id, t("telegram.private", self._lang))
        else:
            await self._bot.send_message(chat_id, t("telegram.not_yet", self._lang_of(profile_id)))

    async def _link(self, chat_id: int, account: str, words: str) -> None:
        code = link_code_words(words)
        if code is None:  # not a try at a code: counted by neither count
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
            wrong = self._wrong.get(account, 0) + 1
            self._wrong[account] = wrong
            if wrong >= ACCOUNT_WRONG_MAX:
                self._ignored[account] = self._clock() + IGNORED_S
                del self._wrong[account]
            await self._bot.send_message(chat_id, t("telegram.link_wrong", self._lang))
            return
        self._wrong.pop(account, None)
        found = await asyncio.to_thread(self._household.find, profile_id)
        name = found.name if found is not None and found.name else ""
        await self._bot.send_message(
            chat_id, t("telegram.linked", self._lang_of(profile_id, found), name=name)
        )

    def _lang_of(self, profile_id: str, found: Any = None) -> str:
        if found is None:
            found = self._household.find(profile_id)
        return found.lang if found is not None else self._lang


@contextlib.asynccontextmanager
async def telegram_channel(
    bot: BotApi, household: Household, *, lang: str
) -> AsyncIterator[TelegramChannel]:
    """The channel as a task beside Jarvis, until the block ends; the client is closed."""
    channel = TelegramChannel(bot, household, lang=lang)
    task = asyncio.create_task(channel.run(), name="telegram")
    try:
        yield channel
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await bot.aclose()
