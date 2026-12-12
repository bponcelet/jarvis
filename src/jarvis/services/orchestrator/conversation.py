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
    _threads: dict[str | None, list[Exchange]] = field(default_factory=dict, init=False, repr=False)
    _speaker: str | None = field(default=None, init=False, repr=False)  # the thread in use
    # The exchange the room just heard, from another speaker's thread (a follow-up).
    _heard: Exchange | None = field(default=None, init=False, repr=False)
    _last_at: dict[str | None, float] = field(default_factory=dict, init=False, repr=False)

    @property
    def turns(self) -> list[Exchange]:
        """The speaker's thread, oldest turn first."""
        return self._threads.get(self._speaker, [])

    @property
    def heard_from_another(self) -> bool:
        """Whether the last exchange sent is another speaker's (a follow-up): its offer
        to note something was not made to this speaker."""
        return self._heard is not None

    def select(self, speaker: str | None, *, follow_up: bool, now: float) -> None:
        """Pick the thread for a new turn of `speaker` (a profile id; None for a guest).

        The speaker gets their own earlier turns only. A reply inside the follow-up
        window (`follow_up`) from someone else also gets the exchange the room has just
        heard, the last of the thread in use, and nothing older; the new turn goes into
        the speaker's own thread, so no one's turns reach another's thread. A thread
        without a turn of its own for `idle_reset_s` starts again; a follow-up after
        that long is none.
        `now`: a monotonic clock, in seconds.
        """
        idle = self.settings.idle_reset_s
        if idle:  # each thread on its own: a busy house does not keep a guest's alive
            for owner, last in list(self._last_at.items()):
                if now - last >= idle:
                    self._threads.pop(owner, None)
                    del self._last_at[owner]
        previous = self._threads.get(self._speaker, [])
        shared = follow_up and speaker != self._speaker and previous
        self._heard = previous[-1] if shared else None
        self._speaker = speaker
        self._last_at[speaker] = now

    def messages(self, question: str, context: str = "") -> list[ChatMessage]:
        history = [message for turn in self._sent() for message in turn]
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
            call.name for turn in self._sent() for message in turn for call in message.tool_calls
        ]
        return tuple(dict.fromkeys(names))

    def last_answer(self) -> str:
        """What Jarvis said last, as sent with this turn; "" at the start."""
        return self.last_exchange()[1]

    def last_exchange(self) -> tuple[str, str]:
        """The last question and answer sent with this turn, ("", "") at the start."""
        sent = self._sent()
        if not sent:
            return "", ""
        return sent[-1][0].content, sent[-1][-1].content

    def _sent(self) -> list[Exchange]:
        own = self.turns
        return [*own, self._heard] if self._heard is not None else own

    def add(self, question: str, answer: str, trace: Sequence[ChatMessage] = ()) -> None:
        """Keep a turn: `trace` holds its tool calls, each followed by its results.

        Past `history_turns`, the thread is cut back to its last `trim_to` turns."""
        if not answer:
            return
        turns = self._threads.setdefault(self._speaker, [])
        self._heard = None  # this turn's answer is now the last one heard
        turns.append(
            (
                ChatMessage(role="user", content=question),
                *trace,
                ChatMessage(role="assistant", content=answer),
            )
        )
        if len(turns) > self.settings.history_turns:
            del turns[: len(turns) - self.settings.trim_to]
