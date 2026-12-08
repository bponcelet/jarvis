"""LLM client over an OpenAI-compatible API (ticket P-03).

The server is simulated with `httpx2.MockTransport` (httpx2 is the HTTP library of
openai) streaming server-sent events: no network and no model in unit tests.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx2
import pytest

from jarvis.backends.openai_compatible import OpenAICompatibleLLM
from jarvis.shared.config import LLMSettings
from jarvis.shared.engines import (
    ChatMessage,
    EngineUnavailableError,
    LLMClient,
    LLMDelta,
    ToolCallRequest,
    ToolSpec,
)

BASE_URL = "http://llm.test:11434/v1"
SETTINGS = LLMSettings(base_url=BASE_URL, model="mistral-small3.2:24b")
QUESTION = [ChatMessage(role="user", content="Quelle heure est-il ?")]
TIMER = ToolSpec(
    name="set_timer",
    description="Start a timer",
    parameters={"type": "object", "properties": {"minutes": {"type": "integer"}}},
)


def chunk(delta: dict[str, Any] | None = None, finish: str | None = None) -> dict[str, Any]:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": SETTINGS.model,
        "choices": choices,
    }


def text_chunks(*pieces: str, finish: str = "stop") -> list[dict[str, Any]]:
    first = [chunk({"role": "assistant", "content": ""})]
    return [*first, *(chunk({"content": p}) for p in pieces), chunk({}, finish)]


def call_fragment(
    index: int, *, id: str | None = None, name: str | None = None, arguments: str = ""
) -> dict[str, Any]:
    function: dict[str, Any] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    fragment: dict[str, Any] = {"index": index, "function": function}
    if id is not None:
        fragment |= {"id": id, "type": "function"}
    return chunk({"tool_calls": [fragment]})


class EventStream(httpx2.AsyncByteStream):
    """Server-sent events, one chunk at a time; can fail midway and records closing."""

    def __init__(self, chunks: Sequence[dict[str, Any]], fail_after: int | None = None):
        self.chunks = chunks
        self.fail_after = fail_after
        self.sent = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for item in self.chunks:
            if self.fail_after is not None and self.sent >= self.fail_after:
                raise httpx2.ReadError("connection reset")
            self.sent += 1
            yield f"data: {json.dumps(item)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.closed = True


class Server:
    """Records requests and answers each with a stream or an error."""

    def __init__(self, respond: Callable[[httpx2.Request], httpx2.Response]):
        self.respond = respond
        self.requests: list[httpx2.Request] = []

    @classmethod
    def streaming(cls, chunks: Sequence[dict[str, Any]], **stream: Any) -> Server:
        server = cls(lambda request: server.stream_response(chunks, **stream))
        return server

    def stream_response(self, chunks: Sequence[dict[str, Any]], **stream: Any) -> httpx2.Response:
        self.stream = EventStream(chunks, **stream)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=self.stream
        )

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.respond(request)

    @property
    def body(self) -> dict[str, Any]:
        result: dict[str, Any] = json.loads(self.requests[-1].content)
        return result

    def client(self, settings: LLMSettings = SETTINGS) -> OpenAICompatibleLLM:
        transport = httpx2.MockTransport(self.handler)
        return OpenAICompatibleLLM(settings, http_client=httpx2.AsyncClient(transport=transport))


async def collect(
    llm: LLMClient, messages: Sequence[ChatMessage] = QUESTION, **kwargs: Any
) -> list[LLMDelta]:
    return [delta async for delta in llm.stream_chat(messages, **kwargs)]


def texts(deltas: Sequence[LLMDelta]) -> list[str]:
    return [d.text for d in deltas if d.text]


def calls(deltas: Sequence[LLMDelta]) -> list[ToolCallRequest]:
    return [d.tool_call for d in deltas if d.tool_call is not None]


# --- Streaming text ---------------------------------------------------------------------


def test_is_an_llm_client() -> None:
    assert isinstance(Server.streaming([]).client(), LLMClient)


async def test_text_is_streamed_in_order_then_stop() -> None:
    server = Server.streaming(text_chunks("Il est ", "dix ", "heures."))
    deltas = await collect(server.client())

    assert texts(deltas) == ["Il est ", "dix ", "heures."]
    assert deltas[-1] == LLMDelta(finish_reason="stop")
    assert [d.finish_reason for d in deltas].count("stop") == 1


async def test_request_uses_configured_model_and_generation_limits() -> None:
    server = Server.streaming(text_chunks("Oui."))
    await collect(server.client(), temperature=0.2, max_tokens=64)

    request = server.requests[-1]
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    body = server.body
    assert body["model"] == "mistral-small3.2:24b"
    assert body["stream"] is True
    assert (body["temperature"], body["max_tokens"]) == (0.2, 64)
    assert body["messages"] == [{"role": "user", "content": "Quelle heure est-il ?"}]
    assert "tools" not in body  # no tools offered: none sent


async def test_thinking_is_off_and_top_p_left_to_the_server_by_default() -> None:
    # Qwen3.6 thinks before answering unless told not to: seconds lost on a voice turn (M1-02).
    server = Server.streaming(text_chunks("Oui."))
    await collect(server.client())
    assert server.body["reasoning_effort"] == "none"
    assert "top_p" not in server.body


async def test_sampling_and_thinking_come_from_the_configuration() -> None:
    settings = LLMSettings(base_url=BASE_URL, model="gemma4:26b", top_p=0.95, reasoning="default")
    server = Server.streaming(text_chunks("Oui."))
    await collect(server.client(settings))
    assert server.body["top_p"] == 0.95
    assert "reasoning_effort" not in server.body  # the model's own default


@pytest.mark.parametrize("keep_alive", [-1, "30m"])
async def test_keep_alive_goes_with_every_request(keep_alive: int | str) -> None:
    # Ollama unloads the model after 5 idle minutes by default; reloading costs 25 s (M1-04).
    settings = LLMSettings(base_url=BASE_URL, model="gemma4:26b", keep_alive=keep_alive)
    server = Server.streaming(text_chunks("Oui."))
    await collect(server.client(settings))
    assert server.body["keep_alive"] == keep_alive


async def test_no_keep_alive_is_sent_when_unset() -> None:
    # Servers other than Ollama may refuse a field they do not know.
    settings = LLMSettings(base_url=BASE_URL, model="gemma4:26b", keep_alive=None)
    server = Server.streaming(text_chunks("Oui."))
    await collect(server.client(settings))
    assert "keep_alive" not in server.body


async def test_switching_model_is_configuration_only() -> None:
    server = Server.streaming(text_chunks("Oui."))
    await collect(server.client(LLMSettings(base_url=BASE_URL, model="qwen3.6:27b")))
    assert server.body["model"] == "qwen3.6:27b"


async def test_cut_at_max_tokens_is_reported_as_length() -> None:
    server = Server.streaming(text_chunks("Il était ", "une fois", finish="length"))
    deltas = await collect(server.client(), max_tokens=3)
    assert deltas[-1] == LLMDelta(finish_reason="length")


async def test_chunks_without_choices_are_ignored() -> None:
    # With stream_options.include_usage, the last chunk has usage and no choices.
    usage = chunk() | {"usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}
    server = Server.streaming([*text_chunks("Oui."), usage])
    assert texts(await collect(server.client())) == ["Oui."]


# --- Tools ------------------------------------------------------------------------------


async def test_tools_are_offered_as_functions() -> None:
    server = Server.streaming(text_chunks("D'accord."))
    await collect(server.client(), tools=[TIMER])

    assert server.body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "set_timer",
                "description": "Start a timer",
                "parameters": TIMER.parameters,
            },
        }
    ]


async def test_fragmented_tool_calls_are_reassembled() -> None:
    server = Server.streaming(
        [
            chunk({"role": "assistant", "content": None}),
            call_fragment(0, id="call_a", name="set_timer", arguments='{"min'),
            call_fragment(0, arguments='utes": '),
            call_fragment(1, id="call_b", name="set_timer", arguments='{"minutes": 2}'),
            call_fragment(0, arguments="5}"),
            chunk({}, "tool_calls"),
        ]
    )
    deltas = await collect(server.client(), tools=[TIMER])

    assert calls(deltas) == [
        ToolCallRequest(id="call_a", name="set_timer", arguments={"minutes": 5}),
        ToolCallRequest(id="call_b", name="set_timer", arguments={"minutes": 2}),
    ]
    assert deltas[-1] == LLMDelta(finish_reason="tool_calls")


async def test_tool_calls_with_stop_finish_are_reported_as_tool_calls() -> None:
    # Ollama ends a turn with tool calls with finish_reason "stop".
    server = Server.streaming(
        [
            call_fragment(0, id="call_a", name="set_timer", arguments='{"minutes": 5}'),
            chunk({}, "stop"),
        ]
    )
    deltas = await collect(server.client(), tools=[TIMER])
    assert deltas[-1] == LLMDelta(finish_reason="tool_calls")


@pytest.mark.parametrize("raw", ['{"minutes": 5', "[5]", '"five"'])
async def test_arguments_that_are_not_a_json_object_are_kept_raw(raw: str) -> None:
    server = Server.streaming(
        [call_fragment(0, id="call_a", name="set_timer", arguments=raw), chunk({}, "tool_calls")]
    )
    (call,) = calls(await collect(server.client(), tools=[TIMER]))

    assert call.arguments == {}
    assert call.invalid_arguments == raw  # never executed (engines.ToolCallRequest)


async def test_empty_arguments_are_an_empty_object() -> None:
    server = Server.streaming(
        [call_fragment(0, id="call_a", name="stop_music"), chunk({}, "tool_calls")]
    )
    (call,) = calls(await collect(server.client()))
    assert (call.arguments, call.invalid_arguments) == ({}, None)


async def test_missing_call_id_gets_one() -> None:
    server = Server.streaming(
        [call_fragment(0, name="set_timer", arguments="{}"), chunk({}, "tool_calls")]
    )
    (call,) = calls(await collect(server.client(), tools=[TIMER]))
    assert call.id


async def test_conversation_with_tool_results_is_sent_in_openai_format() -> None:
    server = Server.streaming(text_chunks("Minuteur lancé."))
    history = [
        ChatMessage(role="system", content="Tu es Jarvis."),
        ChatMessage(role="user", content="Minuteur de cinq minutes"),
        ChatMessage(
            role="assistant",
            tool_calls=(
                ToolCallRequest(id="call_a", name="set_timer", arguments={"minutes": 5}),
                ToolCallRequest(id="call_b", name="set_timer", invalid_arguments="{oops"),
            ),
        ),
        ChatMessage(
            role="tool", content='{"status": "done"}', tool_call_id="call_a", name="set_timer"
        ),
    ]
    await collect(server.client(), history, tools=[TIMER])

    assert server.body["messages"] == [
        {"role": "system", "content": "Tu es Jarvis."},
        {"role": "user", "content": "Minuteur de cinq minutes"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "set_timer", "arguments": '{"minutes": 5}'},
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "set_timer", "arguments": "{oops"},
                },
            ],
        },
        {
            "role": "tool",
            "content": '{"status": "done"}',
            "tool_call_id": "call_a",
            "name": "set_timer",
        },
    ]


# --- Failures ---------------------------------------------------------------------------


async def test_empty_conversation_is_rejected() -> None:
    server = Server.streaming(text_chunks("Oui."))
    with pytest.raises(ValueError, match="empty"):
        await collect(server.client(), [])
    assert server.requests == []


async def test_unreachable_server() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(EngineUnavailableError, match=r"llm\.test:11434"):
        await collect(Server(refuse).client())


async def test_missing_model_suggests_pulling_it() -> None:
    def not_found(request: httpx2.Request) -> httpx2.Response:
        error = {
            "error": {"message": 'model "mistral-small3.2:24b" not found, try pulling it first'}
        }
        return httpx2.Response(404, json=error)

    with pytest.raises(EngineUnavailableError, match=r"ollama pull mistral-small3\.2:24b"):
        await collect(Server(not_found).client())


async def test_server_error() -> None:
    server = Server(lambda request: httpx2.Response(500, json={"error": {"message": "boom"}}))
    with pytest.raises(EngineUnavailableError, match="500"):
        await collect(server.client())


async def test_failure_during_the_stream_comes_after_the_text_already_sent() -> None:
    server = Server.streaming(text_chunks("Il est ", "dix ", "heures."), fail_after=2)
    received: list[LLMDelta] = []
    with pytest.raises(EngineUnavailableError):
        async for delta in server.client().stream_chat(QUESTION):
            received.append(delta)
    assert texts(received) == ["Il est "]
    assert all(d.finish_reason is None for d in received)


async def test_closing_the_stream_early_releases_the_connection() -> None:
    server = Server.streaming(text_chunks(*[f"mot{i} " for i in range(50)]))
    stream = server.client().stream_chat(QUESTION)
    assert isinstance(stream, AsyncIterator)
    first = await anext(stream)
    second = await anext(stream)
    assert texts([first, second]) == ["mot0 ", "mot1 "]  # the empty role chunk is skipped
    await stream.aclose()  # type: ignore[attr-defined]

    assert server.stream.closed
    assert server.stream.sent < 50


async def test_an_openai_api_key_from_the_environment_is_never_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-secret")
    server = Server.streaming(text_chunks("Oui."))
    await collect(server.client())
    assert "sk-real-secret" not in server.requests[-1].headers.get("authorization", "")


# --- Logs -------------------------------------------------------------------------------


async def test_log_gives_timings_and_counts_never_the_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = Server.streaming(text_chunks("Il est ", "dix ", "heures."))
    with caplog.at_level(logging.INFO, logger="jarvis.backends.openai_compatible"):
        await collect(server.client())

    (record,) = [r for r in caplog.records if r.name == "jarvis.backends.openai_compatible"]
    fields = record.__dict__
    assert fields["model"] == "mistral-small3.2:24b"
    assert fields["first_token_ms"] >= 0 and fields["total_ms"] >= fields["first_token_ms"]
    assert (fields["chunks"], fields["tool_calls"], fields["finish_reason"]) == (3, 0, "stop")
    logged = record.getMessage() + json.dumps({k: str(v) for k, v in fields.items()})
    assert "heures" not in logged and "Quelle heure" not in logged
