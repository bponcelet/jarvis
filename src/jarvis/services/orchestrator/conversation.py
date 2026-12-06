"""The conversation kept for the model: system prompt and last exchanges (P-04, P-05)."""

from __future__ import annotations

from dataclasses import dataclass, field

from jarvis.shared.engines import ChatMessage

HISTORY_TURNS = 4  # previous exchanges sent back to the model


@dataclass
class Conversation:
    """In memory for this run only. Tool calls and results stay within their turn."""

    system: str
    turns: list[tuple[str, str]] = field(default_factory=list)

    def messages(self, question: str) -> list[ChatMessage]:
        history = [
            message
            for asked, answered in self.turns[-HISTORY_TURNS:]
            for message in (
                ChatMessage(role="user", content=asked),
                ChatMessage(role="assistant", content=answered),
            )
        ]
        return [
            ChatMessage(role="system", content=self.system),
            *history,
            ChatMessage(role="user", content=question),
        ]

    def add(self, question: str, answer: str) -> None:
        if answer:
            self.turns.append((question, answer))
