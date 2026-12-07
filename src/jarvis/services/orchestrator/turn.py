"""One turn of the conversation, with tools (ticket P-05).

The model streams its answer; when it calls tools, each call goes to the registry,
which asks `policy` and runs only what is allowed (AGENTS rule 3). Then:

- a tool that acts (a timer) confirms itself with a message from the locales, and only
  when its status is `done`; otherwise Jarvis says it failed or could not check
  (AGENTS rules 6 and 8). No second round: faster, and the model cannot claim success;
- a tool that informs (the time, the weather) goes back to the model inside a tagged
  `<data>` block, never as instructions (AGENTS rule 5), and the model answers.

Tools that send data out of the house announce a check first ("Je regarde."), which
covers the network wait. Fixed messages end with a newline: the sentence splitter
speaks them at once.

`trace` keeps the tool calls of the turn and a short form of their results (status and
summary, without the data) for the conversation history.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import ChatMessage, LLMClient, ToolCallRequest
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

MAX_ROUNDS = 3  # the last one offers no tools: the model must answer
TEMPERATURE = 0.15  # Mistral's recommendation for Small 3.2; 0.4 skipped tool calls (P-05)


def data_block(source: str, outcome: ToolOutcome, *, with_data: bool = True) -> str:
    """A tool result as data for the model; its content cannot close the block."""
    content: dict[str, object] = {"status": outcome.status, "summary": outcome.summary}
    if with_data:
        content["data"] = outcome.data
    body = json.dumps(content, ensure_ascii=False).replace("</data", "<\\/data")
    return f'<data source="{source}" status="{outcome.status}" untrusted="true">\n{body}\n</data>'


class Turn:
    def __init__(
        self,
        llm: LLMClient,
        conversation: Conversation,
        *,
        registry: ToolRegistry | None,
        conversation_id: str,
        profile_id: str | None = None,
        max_rounds: int = MAX_ROUNDS,
        temperature: float = TEMPERATURE,
    ) -> None:
        self._llm = llm
        self._conversation = conversation
        self._registry = registry
        self._conversation_id = conversation_id
        self._profile_id = profile_id
        self._max_rounds = max_rounds
        self._temperature = temperature
        self._said: list[str] = []
        self._trace: list[ChatMessage] = []

    @property
    def answer(self) -> str:
        """Everything said in this turn, for the conversation history."""
        return " ".join("".join(self._said).split())

    @property
    def trace(self) -> tuple[ChatMessage, ...]:
        """The tool calls of this turn, each round followed by its results in short."""
        return tuple(self._trace)

    async def reply(self, question: str, lang: str) -> AsyncIterator[str]:
        """The text to speak, as it comes."""
        messages = self._conversation.messages(question)
        specs = self._registry.specs(self._profile_id) if self._registry else []
        checked = False
        for round_index in range(self._max_rounds):
            offered = specs if round_index < self._max_rounds - 1 else []
            round_text: list[str] = []
            requests: list[ToolCallRequest] = []
            stream = self._llm.stream_chat(messages, offered, temperature=self._temperature)
            try:
                async for delta in stream:
                    if delta.text:
                        round_text.append(delta.text)
                        yield self._say(delta.text)
                    elif delta.tool_call is not None and offered:
                        requests.append(delta.tool_call)
            finally:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()
            if not requests or self._registry is None:
                return

            registry = self._registry
            if not checked and any(
                (tool := registry.tool(request.name)) is not None and tool.egress
                for request in requests
            ):
                checked = True
                yield self._say(self._apart(t("tool.checking", lang)))
            messages.append(
                ChatMessage(
                    role="assistant", content="".join(round_text), tool_calls=tuple(requests)
                )
            )
            trace = [ChatMessage(role="assistant", content="", tool_calls=tuple(requests))]
            ran = []
            for request in requests:
                tool, outcome = await registry.run(
                    request,
                    conversation_id=self._conversation_id,
                    profile_id=self._profile_id,
                    lang=lang,
                )
                ran.append((tool, outcome))
                source = registry.source(request.name)
                for target, with_data in ((messages, True), (trace, False)):
                    target.append(
                        ChatMessage(
                            role="tool",
                            content=data_block(source, outcome, with_data=with_data),
                            tool_call_id=request.id,
                            name=request.name,
                        )
                    )
            # Kept before speaking: an interruption now must not hide a timer that runs.
            self._trace += trace
            needs_model = False
            for tool, outcome in ran:
                if outcome.speech:
                    yield self._say(self._apart(outcome.speech))
                elif tool is None or tool.side_effect == "none":
                    needs_model = True
                elif outcome.status is ToolStatus.DONE:
                    needs_model = True  # done without a fixed message: the model may say so
                else:
                    yield self._say(self._apart(t(f"tool.{outcome.status}", lang)))
            if not needs_model:
                return

    def _apart(self, message: str) -> str:
        """A fixed message as a sentence of its own, even after unfinished model text."""
        before = "".join(self._said)
        newline = "\n" if before and not before[-1].isspace() else ""
        return f"{newline}{message}\n"

    def _say(self, text: str) -> str:
        self._said.append(text)
        return text
