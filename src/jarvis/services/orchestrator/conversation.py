"""The conversation kept for the model: system prompt and last exchanges (P-04 to P-06)."""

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

    `context` (the remembered facts, P-06, and the clock, M1-12) goes with the question
    being asked and is not
    kept: the start of the prompt stays the same from turn to turn, so Ollama reuses it.
    """

    system: str
    turns: list[tuple[ChatMessage, ...]] = field(default_factory=list)

    def messages(self, question: str, context: str = "") -> list[ChatMessage]:
        history = [message for turn in self.turns[-HISTORY_TURNS:] for message in turn]
        asked = f"{context}\n\n{question}" if context else question
        return [
            ChatMessage(role="system", content=self.system),
            *history,
            ChatMessage(role="user", content=asked),
        ]

    def recent_tools(self) -> tuple[str, ...]:
        """The tools called in the turns still sent to the model, first called first.

        They stay offered when tools are chosen per turn (M2-01): "Et annule-le." names
        no timer, yet answers one.
        """
        names = [
            call.name
            for turn in self.turns[-HISTORY_TURNS:]
            for message in turn
            for call in message.tool_calls
        ]
        return tuple(dict.fromkeys(names))

    def last_answer(self) -> str:
        """What Jarvis said last, "" at the start."""
        return self.last_exchange()[1]

    def last_exchange(self) -> tuple[str, str]:
        """The last question and its answer, ("", "") at the start."""
        if not self.turns:
            return "", ""
        return self.turns[-1][0].content, self.turns[-1][-1].content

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
