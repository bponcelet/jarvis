"""The Telegram Bot API, the four methods M3-08 needs, over `httpx` (ADR 0021).

The token sits in every URL, and `httpx` puts URLs in its log lines and its exceptions:
an error leaves this module as `BotError` carrying the exception's type only, with no
cause, and the `httpx` and `httpcore` loggers stay at WARNING (`quiet_http_logs`).
Payloads (user ids, names, texts) are never logged here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

API_URL = "https://api.telegram.org"
# Updates the channel reads: messages (`/link`) and the buttons' answers.
ALLOWED_UPDATES = ("message", "callback_query")


class BotError(Exception):
    """A Bot API call that failed; its text is the error's type only, never a URL."""


@dataclass(frozen=True)
class Button:
    """An inline button: `data` comes back in the callback query (64 bytes at most)."""

    text: str
    data: str


def quiet_http_logs() -> None:
    """`httpx` logs each request's URL at INFO, and the URL holds the token."""
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


class BotApi:
    """One bot, by its token. Long polling only: no webhook, no port opened."""

    def __init__(
        self,
        token: str,
        *,
        poll_timeout_s: int = 30,
        api_url: str = API_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        quiet_http_logs()
        self.poll_timeout_s = poll_timeout_s
        # Longer than the server's own wait: a long poll ends on Telegram's side first.
        self.read_timeout_s = poll_timeout_s + 15.0
        self._client = httpx.AsyncClient(
            base_url=f"{api_url.rstrip('/')}/bot{token}/",
            timeout=httpx.Timeout(10.0, read=self.read_timeout_s),
            transport=transport,
        )

    def __repr__(self) -> str:
        return "BotApi(<token hidden>)"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_updates(self, offset: int, *, wait: bool = True) -> list[dict[str, Any]]:
        """The updates from `offset` on, waiting up to `poll_timeout_s` for one; with
        `wait` False, only those waiting now (the backlog at the start)."""
        result = await self._call(
            "getUpdates",
            {
                "offset": offset,
                "timeout": self.poll_timeout_s if wait else 0,
                "allowed_updates": list(ALLOWED_UPDATES),
            },
        )
        return list(result) if isinstance(result, list) else []

    async def send_message(
        self, chat_id: int, text: str, buttons: list[Button] | None = None
    ) -> int:
        """Send `text`, with `buttons` on one row; returns the message's id."""
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if buttons:
            row = [{"text": button.text, "callback_data": button.data} for button in buttons]
            payload["reply_markup"] = {"inline_keyboard": [row]}
        result = await self._call("sendMessage", payload)
        if not isinstance(result, dict) or not isinstance(result.get("message_id"), int):
            raise BotError("unexpected answer")
        return int(result["message_id"])

    async def answer_callback(self, callback_id: str, text: str | None = None) -> None:
        """Answer a button press (the phone stops waiting), with a short note."""
        payload: dict[str, Any] = {"callback_query_id": callback_id}
        if text:
            payload["text"] = text
        await self._call("answerCallbackQuery", payload)

    async def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        """Replace a message's text; its buttons go."""
        await self._call(
            "editMessageText", {"chat_id": chat_id, "message_id": message_id, "text": text}
        )

    async def _call(self, method: str, payload: dict[str, Any]) -> Any:
        error: BotError | None
        try:
            response = await self._client.post(method, json=payload)
        except httpx.HTTPError as exc:
            error = BotError(type(exc).__name__)
        else:
            error = _refused(response)
            if error is None:
                return response.json().get("result")
        # Raised outside the `except`: no cause or context that would carry the URL.
        raise error


def _refused(response: httpx.Response) -> BotError | None:
    if response.status_code != 200:
        return BotError(f"HTTP {response.status_code}")
    try:
        body = response.json()
    except ValueError:
        return BotError("not JSON")
    if not isinstance(body, dict) or body.get("ok") is not True:
        return BotError("refused")
    return None
