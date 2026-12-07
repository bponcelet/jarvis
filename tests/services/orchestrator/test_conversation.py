"""The conversation kept for the model (tickets P-04, P-05)."""

from __future__ import annotations

from jarvis.services.orchestrator.conversation import HISTORY_TURNS, Conversation
from jarvis.shared.engines import ChatMessage, ToolCallRequest

CALL = ToolCallRequest(id="c0", name="weather_forecast", arguments={"day": "tomorrow"})
TRACE = (
    ChatMessage(role="assistant", content="", tool_calls=(CALL,)),
    ChatMessage(role="tool", content="<data>failed</data>", tool_call_id="c0", name=CALL.name),
)


def test_a_question_follows_the_system_prompt() -> None:
    messages = Conversation(system="Tu es Jarvis.").messages("Salut")
    assert messages == [
        ChatMessage(role="system", content="Tu es Jarvis."),
        ChatMessage(role="user", content="Salut"),
    ]


def test_the_tools_of_a_past_turn_stay_between_its_question_and_its_answer() -> None:
    # Without them, the model sees answers given without tools and stops calling them:
    # "Je lance le minuteur." with no timer (P-05, Ben's first session).
    conversation = Conversation(system="s")
    conversation.add("Météo demain ?", "Je regarde. Je ne sais pas où est la maison.", TRACE)
    messages = conversation.messages("Un minuteur de 10 secondes.")
    roles = [m.role for m in messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert messages[2].tool_calls == (CALL,) and messages[3].tool_call_id == "c0"
    assert messages[4].content == "Je regarde. Je ne sais pas où est la maison."


def test_only_the_last_turns_are_kept_whole() -> None:
    conversation = Conversation(system="s")
    for index in range(HISTORY_TURNS + 2):
        conversation.add(f"question {index}", f"answer {index}", TRACE if index % 2 else ())
    messages = conversation.messages("now")
    asked = [m.content for m in messages if m.role == "user"]
    assert asked == [f"question {index}" for index in range(2, HISTORY_TURNS + 2)] + ["now"]
    # Every tool call kept has its result: a turn is never cut in the middle.
    calls = [m for m in messages if m.tool_calls]
    results = [m for m in messages if m.role == "tool"]
    assert len(calls) == len(results) == HISTORY_TURNS // 2


def test_a_turn_with_nothing_said_is_not_kept() -> None:
    conversation = Conversation(system="s")
    conversation.add("Stop.", "", TRACE)
    assert conversation.messages("?") == [
        ChatMessage(role="system", content="s"),
        ChatMessage(role="user", content="?"),
    ]
