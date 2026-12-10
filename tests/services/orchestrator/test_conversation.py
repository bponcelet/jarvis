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


def test_the_context_comes_before_the_question_for_this_turn_only() -> None:
    # Remembered facts (P-06) go with the question being asked, never into the history:
    # the start of the prompt stays the same, and Ollama keeps it cached.
    conversation = Conversation(system="s")
    block = '<data source="memory">{"facts": ["le vélo est bleu"]}</data>'
    messages = conversation.messages("De quelle couleur est le vélo ?", block)
    assert messages[-1] == ChatMessage(
        role="user", content=f"{block}\n\nDe quelle couleur est le vélo ?"
    )
    conversation.add("De quelle couleur est le vélo ?", "Il est bleu.")
    later = conversation.messages("Merci.")
    assert later[1] == ChatMessage(role="user", content="De quelle couleur est le vélo ?")


def test_a_turn_with_nothing_said_is_not_kept() -> None:
    conversation = Conversation(system="s")
    conversation.add("Stop.", "", TRACE)
    assert conversation.messages("?") == [
        ChatMessage(role="system", content="s"),
        ChatMessage(role="user", content="?"),
    ]


def test_the_last_answer() -> None:
    conversation = Conversation(system="s")
    assert conversation.last_answer() == ""
    conversation.add("Mon frère arrive demain soir.", "Je peux noter ça si tu veux.", TRACE)
    assert conversation.last_answer() == "Je peux noter ça si tu veux."


def test_the_tools_of_the_kept_turns_are_recent() -> None:
    # M2-01: "Annule-le" after a timer keeps the timer tools offered.
    conversation = Conversation(system="s")
    assert conversation.recent_tools() == ()
    conversation.add("Météo demain ?", "Il pleuvra.", TRACE)
    conversation.add("Merci.", "De rien.")
    assert conversation.recent_tools() == ("weather_forecast",)
    for index in range(HISTORY_TURNS):
        conversation.add(f"question {index}", f"answer {index}")
    assert conversation.recent_tools() == ()  # beyond the kept turns
