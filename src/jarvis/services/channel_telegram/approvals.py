"""A parent's approval on Telegram (ticket M3-08, PR 5; ADR 0021).

The registry's `Approver`: each parent's linked account gets the call restated from the
locales (`ToolRegistry.approval_text`, never the model's words: a tool that reads its
target first reads it as that parent's own read, PR 5b), with "Allow" and
"Deny" buttons whose data is the approval's id and nothing else. A press is handed to
the registry (`answer_approval`), which checks it as it arrives (a parent now, the
approval still waiting) and lets the first valid one decide. When the approval ends,
every parent's message says how, and who answered.

What leaves the house (technical spec, section 12): the restated call, the requester's
first name and the first name of the parent who answered. Nothing here is logged but
counts and error types.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from sqlalchemy.exc import SQLAlchemyError

from jarvis.services.channel_telegram.bot import Button
from jarvis.services.household.store import Household, LinkedAccount
from jarvis.services.tool_hub.approvals import ApprovalEnd, ApprovalRequest
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

if TYPE_CHECKING:
    from jarvis.services.tool_hub.registry import ToolRegistry

__all__ = ["ALLOW", "CHANNEL", "DENY", "TelegramApprover"]

log = logging.getLogger(__name__)

CHANNEL = "telegram"  # `channel_link.channel`
ALLOW, DENY = "a:", "d:"  # a button's data: one of these, then the approval's id
PARENTS_EVERY_S = 30.0  # the parents who can be asked are read again this often
DB_ERRORS = (SQLAlchemyError, sqlite3.Error)

_PRESSED = {  # the registry's answer -> what the phone shows the parent who pressed
    "allowed": "telegram.pressed_allowed",
    "denied": "telegram.pressed_denied",
    "not a parent": "telegram.pressed_not_parent",
}


class ApprovalBot(Protocol):
    async def send_message(
        self, chat_id: int, text: str, buttons: list[Button] | None = None
    ) -> int: ...

    async def answer_callback(self, callback_id: str, text: str | None = None) -> None: ...

    async def edit_message(self, chat_id: int, message_id: int, text: str) -> None: ...


@dataclass(frozen=True)
class _Sent:
    """A parent's message for an approval, to edit when it ends."""

    chat_id: int
    message_id: int
    lang: str
    text: str


class TelegramApprover:
    """The parents' phones, for the registry (`tool_hub.approvals.Approver`). `registry`
    is set once both exist; `lang` is for accounts no profile is linked to."""

    def __init__(self, bot: ApprovalBot, household: Household, *, lang: str) -> None:
        self.registry: ToolRegistry | None = None
        self._bot = bot
        self._household = household
        self._lang = lang
        # The parents' accounts as last read: `reachable` is asked on the event loop, and
        # does not read the database. Reads are numbered: the newest one started is kept,
        # whichever thread ends last.
        self._parents: list[LinkedAccount] = []
        self._reads = self._kept = 0
        self._asking: set[str] = set()  # approvals whose messages are being sent
        self._ended: dict[str, ApprovalEnd] = {}  # ...and that ended meanwhile
        self._sent: dict[str, list[_Sent]] = {}

    async def refresh(self) -> None:
        """Read again which parents can be asked."""
        try:
            await self._read_parents()
        except DB_ERRORS as exc:
            log.warning(
                "telegram: the parents' accounts could not be read (%s)", type(exc).__name__
            )

    async def watch(self) -> None:
        """Read the parents now and every `PARENTS_EVERY_S`, until cancelled: a role
        changed from the keyboard is seen within that time."""
        while True:
            try:
                await self.refresh()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # never stops for good: the next read may work
                log.warning("telegram: the parents could not be read (%s)", type(exc).__name__)
            await asyncio.sleep(PARENTS_EVERY_S)

    async def _read_parents(self) -> list[LinkedAccount]:
        self._reads += 1
        number = self._reads
        parents = await asyncio.to_thread(self._household.parent_accounts, CHANNEL)
        if number > self._kept:  # an older read that ends later never undoes a newer one
            self._parents, self._kept = parents, number
        return parents

    def reachable(self) -> bool:
        return bool(self._parents)

    async def ask(self, request: ApprovalRequest) -> None:
        """Send the request to every parent's account, each in their language; a phone
        that fails never stops the others."""
        approval_id = request.id
        self._asking.add(approval_id)
        sent: list[_Sent] = []
        try:
            try:
                parents = await self._read_parents()
                who = await asyncio.to_thread(self._name_of, request.call.profile_id)
            except DB_ERRORS as exc:  # a database busy a moment: the parents last read
                kind = type(exc).__name__
                log.warning("telegram: an approval went to the parents last read (%s)", kind)
                parents, who = list(self._parents), None
            # One read per parent, side by side: a parent's phones show one target, and
            # the messages wait for the slowest read, not for their sum (PR 5b).
            firsts = {account.profile_id: account for account in reversed(parents)}
            actions = await asyncio.gather(
                *(self._action(request, account) for account in firsts.values())
            )
            action_of = dict(zip(firsts, actions, strict=True))
            for account in parents:
                lang = account.lang
                text = t(
                    "telegram.approval_ask",
                    lang,
                    who=who or t("telegram.someone", lang),
                    action=action_of[account.profile_id],
                )
                buttons = [
                    Button(t("telegram.allow", lang), ALLOW + approval_id),
                    Button(t("telegram.deny", lang), DENY + approval_id),
                ]
                try:
                    chat_id = int(account.external_id)  # a private chat's id is the user's
                    message_id = await self._bot.send_message(chat_id, text, buttons)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # BotError, or a blocked bot: the others still
                    log.warning("telegram: an approval could not be sent (%s)", type(exc).__name__)
                    continue
                sent.append(_Sent(chat_id, message_id, lang, text))
            log.info("telegram: an approval asked of %d phone(s)", len(sent))
        finally:
            self._asking.discard(approval_id)
            end = self._ended.pop(approval_id, None)
            if end is None:
                self._sent[approval_id] = sent
        if end is not None:  # it ended while its messages were sent
            await self._edit(sent, end)

    async def closed(self, approval_id: str, end: ApprovalEnd) -> None:
        """Every parent's message says how it ended, and who answered; its buttons go."""
        if approval_id in self._asking:
            self._ended[approval_id] = end
            return
        sent = self._sent.pop(approval_id, [])
        if sent:
            await self._edit(sent, end)

    async def pressed(self, callback_id: str, account: str, data: str) -> None:
        """A parent pressed "Allow" or "Deny": handed to the registry, which checks it,
        and the phone is told what came of it."""
        allow = data.startswith(ALLOW)
        approval_id = data[len(ALLOW) :] if allow or data.startswith(DENY) else ""
        try:
            profile_id, lang = await asyncio.to_thread(self._profile_of, account)
        except DB_ERRORS as exc:
            log.warning("telegram: a press could not be read (%s)", type(exc).__name__)
            await self._bot.answer_callback(callback_id, t("telegram.pressed_failed", self._lang))
            return
        key = "telegram.pressed_gone"
        if approval_id and self.registry is not None:
            answered = await self.registry.answer_approval(
                approval_id, profile_id=profile_id, allow=allow
            )
            key = _PRESSED.get(answered.reason, key)
        await self._bot.answer_callback(callback_id, t(key, lang))

    async def _action(self, request: ApprovalRequest, account: LinkedAccount) -> str:
        """The call as `account`'s parent reads it; the sentence naming the tool when the
        registry cannot say more (an error is logged by type, never stops the others)."""
        lang = account.lang
        if self.registry is None:
            return t("approval.action", lang, tool=request.call.tool)
        try:
            return await self.registry.approval_text(request, account.profile_id, lang)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():  # the request itself is cancelled
                raise
            log.warning("telegram: an approval's target read was cut")  # not the others
            return self.registry.approval_action(request.call, lang)
        except Exception as exc:
            kind = type(exc).__name__
            log.warning("telegram: an approval's target could not be read (%s)", kind)
            return self.registry.approval_action(request.call, lang)

    async def _edit(self, sent: list[_Sent], end: ApprovalEnd) -> None:
        by = None
        if end.by is not None:
            try:
                by = await asyncio.to_thread(self._name_of, end.by)
            except DB_ERRORS as exc:  # still told how it ended: "un parent"
                kind = type(exc).__name__
                log.warning("telegram: an approval's parent could not be read (%s)", kind)
        for message in sent:
            line = _ending(end, message.lang, by or t("telegram.a_parent", message.lang))
            try:
                await self._bot.edit_message(
                    message.chat_id, message.message_id, f"{message.text}\n\n{line}"
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("telegram: an approval could not be edited (%s)", type(exc).__name__)

    def _name_of(self, profile_id: str | None) -> str | None:
        found = self._household.find(profile_id) if profile_id is not None else None
        return found.name if found is not None and found.name else None

    def _profile_of(self, account: str) -> tuple[str | None, str]:
        profile_id = self._household.linked(CHANNEL, account)
        found = self._household.find(profile_id) if profile_id is not None else None
        return profile_id, found.lang if found is not None else self._lang


def _ending(end: ApprovalEnd, lang: str, by: str) -> str:
    """How an approval ended, as its parents read it (AGENTS rule 8: "done" only when
    the call's envelope says so)."""
    values: dict[str, Any] = {"by": by}
    if end.status == "allowed":
        if end.outcome is ToolStatus.DONE:
            return t("telegram.ended_done", lang, **values)
        if end.outcome is ToolStatus.UNVERIFIED:
            return t("telegram.ended_unverified", lang, **values)
        return t("telegram.ended_failed", lang, **values)
    if end.status == "failed":
        return t("telegram.ended_not_run", lang, **values)
    if end.status == "changed":
        return t("telegram.ended_changed", lang, **values)
    if end.status == "denied":
        return t("telegram.ended_denied", lang, **values)
    if end.status == "stopped":
        return t("telegram.ended_stopped", lang)
    return t("telegram.ended_expired", lang)
