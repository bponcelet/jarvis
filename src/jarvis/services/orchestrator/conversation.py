"""The conversation kept for the model: system prompt and last exchanges (P-04, P-05)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from jarvis.shared.engines import ChatMessage

HISTORY_TURNS = 4  # previous exchanges sent back to the model


@dataclass
class Conversation:
    """In memory for this run only.

    A past turn keeps its tool calls and their results (in short, without the data)
    between its question and its answer. Without them the model sees answers given
    without tools, imitates them, and announces a timer it never started (P-05).
    """

    system: str
    turns: list[tuple[ChatMessage, ...]] = field(default_factory=list)

    def messages(self, question: str) -> list[ChatMessage]:
        history = [message for turn in self.turns[-HISTORY_TURNS:] for message in turn]
        return [
            ChatMessage(role="system", content=self.system),
            *history,
            ChatMessage(role="user", content=question),
        ]

    def add(self, question: str, answer: str, trace: Sequence[ChatMessage] = ()) -> None:
        """Keep a turn: `trace` holds its tool calls, each followed by its results."""
        if answer:
            self.turns.append(
                (
                    ChatMessage(role="user", content=question),
                    *trace,
                    ChatMessage(role="assistant", content=answer),
                )
            )
