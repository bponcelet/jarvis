"""`LLMClient` over an OpenAI-compatible chat API: Ollama, llama.cpp server, vLLM (ticket P-03).

Only HTTP: the server decides which hardware runs the model. Moving from the laptop
to the home server, or from one model to another, is a change of `llm.base_url` or
`llm.model` in the configuration.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx2
import openai

from jarvis.shared.config import LLMSettings
from jarvis.shared.engines import (
    ChatMessage,
    EngineUnavailableError,
    FinishReason,
    LLMDelta,
    ToolCallRequest,
    ToolSpec,
)

log = logging.getLogger(__name__)

# Local servers ignore the key, but the OpenAI library requires one. A fixed placeholder
# also keeps it from reading OPENAI_API_KEY and sending a real key to the model server.
PLACEHOLDER_API_KEY = "not-used"


class OpenAICompatibleLLM:
    """Streams chat completions from `settings.base_url` with `settings.model`."""

    def __init__(self, settings: LLMSettings, *, http_client: httpx2.AsyncClient | None = None):
        self._settings = settings
        self._client = openai.AsyncOpenAI(
            base_url=settings.base_url,
            api_key=PLACEHOLDER_API_KEY,
            timeout=settings.request_timeout_s,
            max_retries=0,  # a voice turn cannot wait for retries; the caller decides
            http_client=http_client,
        )

    @property
    def model(self) -> str:
        return self._settings.model

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        if not messages:
            raise ValueError("the conversation is empty")
        started = time.perf_counter()
        first_token_ms: float | None = None
        chunks = 0
        calls: dict[int, _PartialCall] = {}
        finish: str | None = None

        request: dict[str, Any] = {
            "model": self.model,
            "messages": [_message(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self._settings.top_p is not None:
            request["top_p"] = self._settings.top_p
        extra: dict[str, Any] = {}
        if self._settings.reasoning == "off":
            # Ollama maps it to `think: false`; models that never think ignore it (M1-02).
            extra["reasoning_effort"] = "none"
        if self._settings.keep_alive is not None:
            # Ollama's own field: how long the model stays loaded after this request (M1-04).
            extra["keep_alive"] = self._settings.keep_alive
        if extra:
            request["extra_body"] = extra
        if tools:
            request["tools"] = [_tool(t) for t in tools]
        try:
            stream = await self._client.chat.completions.create(**request)
        except openai.APIError as exc:
            raise self._unavailable(exc) from exc

        try:
            async for chunk in stream:
                for choice in chunk.choices[:1]:  # one answer was asked for
                    delta = choice.delta
                    if (delta.content or delta.tool_calls) and first_token_ms is None:
                        first_token_ms = (time.perf_counter() - started) * 1000
                    if delta.content:
                        chunks += 1
                        yield LLMDelta(text=delta.content)
                    for fragment in delta.tool_calls or ():
                        calls.setdefault(fragment.index, _PartialCall()).add(fragment)
                    if choice.finish_reason:
                        finish = choice.finish_reason
        except openai.APIError as exc:
            raise self._unavailable(exc) from exc
        except httpx2.HTTPError as exc:  # the connection broke while streaming
            raise EngineUnavailableError(
                f"the LLM server at {self._settings.base_url} stopped answering: {exc}"
            ) from exc
        finally:
            await stream.close()  # also when the caller stops early: ends generation

        requests = [calls[index].request(index) for index in sorted(calls)]
        for call in requests:
            yield LLMDelta(tool_call=call)
        # Ollama ends a turn with tool calls with "stop": what matters is that tools were asked.
        reason: FinishReason = (
            "length" if finish == "length" else "tool_calls" if requests else "stop"
        )
        total_ms = (time.perf_counter() - started) * 1000
        first_ms = round(first_token_ms if first_token_ms is not None else total_ms, 1)
        log.info(
            "LLM answered with %s: first token %.0f ms, total %.0f ms, "
            "%d chunks, %d tool calls (%s)",
            self.model,
            first_ms,
            total_ms,
            chunks,
            len(requests),
            reason,
            extra={
                "model": self.model,
                "first_token_ms": first_ms,
                "total_ms": round(total_ms, 1),
                "chunks": chunks,
                "tool_calls": len(requests),
                "finish_reason": reason,
            },
        )
        yield LLMDelta(finish_reason=reason)

    def _unavailable(self, error: openai.APIError) -> EngineUnavailableError:
        url, model = self._settings.base_url, self.model
        if isinstance(error, openai.APIConnectionError):  # includes timeouts
            return EngineUnavailableError(f"the LLM server at {url} is unreachable: {error}")
        if isinstance(error, openai.NotFoundError):
            return EngineUnavailableError(
                f"model {model!r} is not available at {url}; with Ollama: ollama pull {model}"
            )
        if isinstance(error, openai.APIStatusError):
            return EngineUnavailableError(
                f"the LLM server at {url} answered {error.status_code}: {error.message}"
            )
        return EngineUnavailableError(f"the LLM server at {url} failed: {error}")


@dataclass(slots=True)
class _PartialCall:
    """A tool call streamed in fragments: id and name first, arguments in pieces."""

    id: str = ""
    name: str = ""
    arguments: str = ""

    def add(self, fragment: Any) -> None:
        self.id = self.id or (fragment.id or "")
        if fragment.function is not None:
            self.name = self.name or (fragment.function.name or "")
            self.arguments += fragment.function.arguments or ""

    def request(self, index: int) -> ToolCallRequest:
        call_id = self.id or f"call_{index}"
        raw = self.arguments.strip()
        if not raw:
            return ToolCallRequest(id=call_id, name=self.name)
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError:
            arguments = None
        if not isinstance(arguments, dict):
            return ToolCallRequest(id=call_id, name=self.name, invalid_arguments=self.arguments)
        return ToolCallRequest(id=call_id, name=self.name, arguments=arguments)


def _message(message: ChatMessage) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        wire["content"] = message.content or None
        wire["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": (
                        call.invalid_arguments
                        if call.invalid_arguments is not None
                        else json.dumps(call.arguments, ensure_ascii=False)
                    ),
                },
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id:
        wire["tool_call_id"] = message.tool_call_id
    if message.name:
        wire["name"] = message.name
    return wire


def _tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters or {"type": "object", "properties": {}},
        },
    }


if TYPE_CHECKING:
    from jarvis.shared.engines import LLMClient

    def _check(llm: OpenAICompatibleLLM) -> LLMClient:
        return llm
