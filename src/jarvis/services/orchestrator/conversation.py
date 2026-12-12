"""The conversation kept for the model: system prompt and last exchanges (P-04 to M3-04)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from jarvis.shared.config import ConversationSettings
from jarvis.shared.engines import ChatMessage

Exchange = tuple[ChatMessage, ...]


@dataclass
class Conversation:
    """In memory for this run only.

    A past turn keeps its tool calls and their results (in short, without the data)
    between its question and its answer. Without them the model sees answers given
    without tools, imitates them, and announces a timer it never started (P-05).

    `context` (the remembered facts, P-06, and the clock, M1-12) goes with the question
    being asked and is not kept: the start of the prompt stays the same from turn to turn,
    so Ollama reuses it.

    History follows the speaker (M3-04): each profile has its own thread, and guests
    (no profile) share one. `select` picks the thread of a new turn; without it, every
    turn is in the guests' thread. A thread is cut in steps (`ConversationSettings`).
    """

    system: str
    settings: ConversationSettings = field(default_factory=ConversationSettings)
    _threads: dict[str | None, list[Exchange]] = field(default_factory=dict, repr=False)
    _speaker: str | None = field(default=None, repr=False)  # whose thread is in use
    _last_at: float | None = field(default=None, repr=False)

    @property
    def turns(self) -> list[Exchange]:
        """The thread in use, oldest turn first."""
        return self._threads.setdefault(self._speaker, [])

    def select(self, speaker: str | None, *, follow_up: bool, now: float) -> None:
        """Pick the thread for a new turn of `speaker` (a profile id; None for a guest).

        A reply inside the follow-up window (`follow_up`) continues the thread in use:
        the room has just heard the answer. Otherwise the speaker gets their own earlier
        turns only. After `idle_reset_s` without a turn, every thread starts again.
        `now`: a monotonic clock, in seconds.
        """
        idle = self.settings.idle_reset_s
        if idle and self._last_at is not None and now - self._last_at >= idle:
            self._threads.clear()
        self._last_at = now
        if not follow_up:
            self._speaker = speaker

    def messages(self, question: str, context: str = "") -> list[ChatMessage]:
        history = [message for turn in self.turns for message in turn]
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
            call.name for turn in self.turns for message in turn for call in message.tool_calls
        ]
        return tuple(dict.fromkeys(names))

    def last_answer(self) -> str:
        """What Jarvis said last in this thread, "" at the start."""
        return self.last_exchange()[1]

    def last_exchange(self) -> tuple[str, str]:
        """The last question and its answer in this thread, ("", "") at the start."""
        if not self.turns:
            return "", ""
        return self.turns[-1][0].content, self.turns[-1][-1].content

    def add(self, question: str, answer: str, trace: Sequence[ChatMessage] = ()) -> None:
        """Keep a turn: `trace` holds its tool calls, each followed by its results.

        Past `history_turns`, the thread is cut back to its last `trim_to` turns."""
        if not answer:
            return
        turns = self.turns
        turns.append(
            (
                ChatMessage(role="user", content=question),
                *trace,
                ChatMessage(role="assistant", content=answer),
            )
        )
        if len(turns) > self.settings.history_turns:
            del turns[: len(turns) - self.settings.trim_to]
