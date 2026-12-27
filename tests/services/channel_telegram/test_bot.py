"""The Bot API client (ticket M3-08, ADR 0021): four methods over `httpx`, and a token
that never reaches a log or an exception, even when the network fails."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from jarvis.services.channel_telegram.bot import BotApi, BotError, Button

TOKEN = "123456:SECRET-token-for-tests"


def bot(handler: Any) -> BotApi:
    return BotApi(TOKEN, transport=httpx.MockTransport(handler), poll_timeout_s=1)


def ok(result: Any) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "result": result})


async def test_get_updates_long_polls_from_the_offset() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok([{"update_id": 7, "message": {"text": "hi"}}])

    api = bot(handler)
    updates = await api.get_updates(offset=7)
    await api.aclose()
    assert updates == [{"update_id": 7, "message": {"text": "hi"}}]
    (request,) = seen
    assert request.url.path == f"/bot{TOKEN}/getUpdates"
    body = json.loads(request.content)
    assert body == {"offset": 7, "timeout": 1, "allowed_updates": ["message", "callback_query"]}


async def test_get_updates_without_waiting_asks_for_what_waits_now() -> None:
    # Re-review 2 of PR 101: the backlog at the start, without a live message in it.
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return ok([])

    api = bot(handler)
    await api.get_updates(offset=0, wait=False)
    await api.aclose()
    assert [body["timeout"] for body in seen] == [0]


async def test_send_message_with_buttons_returns_its_id() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return ok({"message_id": 42})

    api = bot(handler)
    sent = await api.send_message(
        5, "Allow?", [Button("Allow", "a:apv_1"), Button("Deny", "d:apv_1")]
    )
    await api.aclose()
    assert sent == 42
    assert bodies == [
        {
            "chat_id": 5,
            "text": "Allow?",
            "reply_markup": {
                "inline_keyboard": [
                    [
                        {"text": "Allow", "callback_data": "a:apv_1"},
                        {"text": "Deny", "callback_data": "d:apv_1"},
                    ]
                ]
            },
        }
    ]


async def test_answer_callback_and_edit_message() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path.rsplit("/", 1)[1], json.loads(request.content)))
        return ok(True)

    api = bot(handler)
    await api.answer_callback("cb1", "Done")
    await api.edit_message(5, 42, "Allowed by Camille")
    await api.aclose()
    assert calls == [
        ("answerCallbackQuery", {"callback_query_id": "cb1", "text": "Done"}),
        ("editMessageText", {"chat_id": 5, "message_id": 42, "text": "Allowed by Camille"}),
    ]


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError(f"cannot reach https://api.telegram.org/bot{TOKEN}/getUpdates"),
        httpx.ReadTimeout(f"timed out: /bot{TOKEN}/getUpdates"),
    ],
)
async def test_a_network_error_never_carries_the_token(
    failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx.Request) -> httpx.Response:
        raise failure

    api = bot(handler)
    with pytest.raises(BotError) as raised:
        await api.get_updates(offset=0)
    await api.aclose()
    assert str(raised.value) == type(failure).__name__
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert TOKEN not in caplog.text and "SECRET" not in caplog.text


async def test_a_refusal_from_telegram_is_an_error_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"ok": False, "description": f"Unauthorized {TOKEN}"})

    api = bot(handler)
    with pytest.raises(BotError, match=r"^HTTP 401$"):
        await api.send_message(5, "x")
    await api.aclose()
    assert TOKEN not in caplog.text


async def test_the_read_timeout_outlasts_the_long_poll() -> None:
    api = BotApi(TOKEN, poll_timeout_s=30)
    assert api.read_timeout_s > 30
    await api.aclose()


async def test_the_client_is_never_shown_with_its_token() -> None:
    api = BotApi(TOKEN)
    assert TOKEN not in repr(api)
    await api.aclose()


async def test_an_answer_that_is_not_a_message_or_not_ok_is_an_error() -> None:
    answers = iter([
        httpx.Response(200, json={"ok": True, "result": True}),
        httpx.Response(200, json={"ok": False, "description": "Bad Request"}),
        httpx.Response(200, content=b"<html>"),
    ])  # fmt: skip
    api = bot(lambda request: next(answers))
    with pytest.raises(BotError, match="unexpected answer"):
        await api.send_message(5, "x")
    with pytest.raises(BotError, match="refused"):
        await api.answer_callback("cb1")
    with pytest.raises(BotError, match="not JSON"):
        await api.edit_message(5, 1, "x")
    await api.aclose()
