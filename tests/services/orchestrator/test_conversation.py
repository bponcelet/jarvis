"""The conversation kept for the model (tickets P-04, P-05, M3-04)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from jarvis.services.orchestrator.conversation import SHARED, Conversation
from jarvis.shared.config import ConversationSettings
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


SHORT = ConversationSettings(history_turns=4, trim_to=2)


def asked(conversation: Conversation) -> list[str]:
    return [m.content for m in conversation.messages("now") if m.role == "user"][:-1]


def test_the_history_is_cut_in_steps() -> None:
    # M3-04: it grows to `history_turns`, then goes back to `trim_to` at once, so the
    # start of the prompt stays the same between two cuts and the cache holds.
    conversation = Conversation(system="s", settings=SHORT)
    seen = []
    for index in range(7):
        conversation.add(f"question {index}", f"answer {index}", TRACE if index % 2 else ())
        seen.append(len(asked(conversation)))
    assert seen == [1, 2, 3, 4, 2, 3, 4]
    assert asked(conversation) == ["question 3", "question 4", "question 5", "question 6"]
    messages = conversation.messages("now")
    # Every tool call kept has its result: a turn is never cut in the middle.
    calls = [m for m in messages if m.tool_calls]
    results = [m for m in messages if m.role == "tool"]
    assert len(calls) == len(results) == 2


def test_the_cut_must_leave_fewer_turns_than_the_length() -> None:
    with pytest.raises(ValidationError, match="trim_to"):
        ConversationSettings(history_turns=4, trim_to=4)
    with pytest.raises(ValidationError):
        ConversationSettings(history_turns=2, trim_to=0)  # the turn just added must stay


def test_the_default_never_sends_more_than_the_old_four_turns() -> None:
    conversation = Conversation(system="s")
    for index in range(9):
        conversation.add(f"question {index}", f"answer {index}")
        assert 3 <= len(asked(conversation)) <= 4 or index < 3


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
    conversation = Conversation(system="s", settings=SHORT)
    assert conversation.recent_tools() == ()
    conversation.add("Météo demain ?", "Il pleuvra.", TRACE)
    conversation.add("Merci.", "De rien.")
    assert conversation.recent_tools() == ("weather_forecast",)
    for index in range(3):
        conversation.add(f"question {index}", f"answer {index}")
    assert conversation.recent_tools() == ()  # beyond the kept turns


# History follows the speaker (M3-04)


def test_outside_the_follow_up_window_a_speaker_gets_only_their_own_turns() -> None:
    conversation = Conversation(system="s")
    conversation.select("prf_a", follow_up=False, now=0.0)
    conversation.add("Je suis allergique aux noix ?", "Oui, aux noix.")
    conversation.select("prf_b", follow_up=False, now=60.0)
    assert asked(conversation) == []  # never the other person's turns
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select(None, follow_up=False, now=120.0)
    assert asked(conversation) == []  # a guest: guest turns only
    conversation.select("prf_a", follow_up=False, now=180.0)
    assert asked(conversation) == ["Je suis allergique aux noix ?"]
    assert conversation.last_answer() == "Oui, aux noix."


def test_inside_the_follow_up_window_another_voice_gets_only_what_the_room_heard() -> None:
    # "Et après-demain ?" from anyone follows the answer just heard, but nothing older,
    # and the new turn goes into the speaker's own thread: no one's turns reach another's.
    conversation = Conversation(system="s")
    conversation.select("prf_a", follow_up=False, now=0.0)
    conversation.add("Je suis allergique à quoi ?", "Aux noix.")
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select("prf_b", follow_up=True, now=10.0)
    assert asked(conversation) == ["Quel temps demain ?"]
    assert conversation.heard_from_another
    assert conversation.last_exchange() == ("Quel temps demain ?", "Il pleuvra.")
    conversation.add("Et après-demain ?", "Du soleil.")
    assert not conversation.heard_from_another
    assert asked(conversation) == ["Et après-demain ?"]
    conversation.select("prf_a", follow_up=False, now=60.0)
    assert asked(conversation) == ["Je suis allergique à quoi ?", "Quel temps demain ?"]
    conversation.select(None, follow_up=False, now=90.0)
    assert asked(conversation) == []


def test_a_follow_up_by_the_same_speaker_is_their_own_thread() -> None:
    conversation = Conversation(system="s")
    conversation.select("prf_a", follow_up=False, now=0.0)
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select("prf_a", follow_up=True, now=5.0)
    assert asked(conversation) == ["Quel temps demain ?"]
    assert not conversation.heard_from_another


def test_a_follow_up_after_a_long_silence_starts_afresh_too() -> None:
    settings = ConversationSettings(idle_reset_s=5)
    conversation = Conversation(system="s", settings=settings)
    conversation.select("prf_a", follow_up=False, now=0.0)
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select("prf_b", follow_up=True, now=6.0)
    assert asked(conversation) == [] and not conversation.heard_from_another
    conversation.add("Et après-demain ?", "Du soleil.")
    conversation.select("prf_a", follow_up=False, now=7.0)
    assert asked(conversation) == []  # B's turn went into B's thread


def test_a_long_silence_starts_a_new_conversation() -> None:
    conversation = Conversation(system="s", settings=ConversationSettings(idle_reset_s=600))
    conversation.select("prf_a", follow_up=False, now=0.0)
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select("prf_a", follow_up=False, now=599.0)
    assert asked(conversation) == ["Quel temps demain ?"]
    conversation.add("Merci.", "De rien.")
    conversation.select("prf_a", follow_up=True, now=1199.0)
    assert asked(conversation) == []  # even a follow-up, after 10 minutes


def test_without_an_idle_limit_nothing_expires() -> None:
    conversation = Conversation(system="s", settings=ConversationSettings(idle_reset_s=0))
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select(SHARED, follow_up=False, now=1e6)
    assert asked(conversation) == ["Quel temps demain ?"]


def test_a_busy_house_does_not_keep_a_member_s_thread_alive() -> None:
    # Each thread expires on its own: one member talking every few minutes does not
    # keep another's.
    conversation = Conversation(system="s", settings=ConversationSettings(idle_reset_s=600))
    conversation.select("prf_b", follow_up=False, now=0.0)
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    for minute in range(1, 15):
        conversation.select("prf_a", follow_up=False, now=minute * 60.0)
        conversation.add(f"question {minute}", f"answer {minute}")
    conversation.select("prf_b", follow_up=False, now=15 * 60.0)
    assert asked(conversation) == []
    conversation.select("prf_a", follow_up=False, now=15 * 60.0 + 1)
    assert asked(conversation)  # the member's own thread is still alive


def test_a_turn_without_a_profile_gets_no_history_and_leaves_none() -> None:
    # Ben's decision (M3-04): a guest, a member not recognised or close voices. A
    # member misheard in a noisy kitchen leaves nothing for the next guest.
    conversation = Conversation(system="s")
    conversation.select("prf_a", follow_up=False, now=0.0)
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select(None, follow_up=False, now=60.0)
    assert asked(conversation) == []
    conversation.add("Mon rendez-vous chez le médecin ?", "Jeudi à 9 heures.")
    conversation.select(None, follow_up=False, now=120.0)
    assert asked(conversation) == []
    conversation.select("prf_a", follow_up=False, now=180.0)
    assert asked(conversation) == ["Quel temps demain ?"]


def test_a_follow_up_without_a_profile_gets_what_the_room_heard() -> None:
    conversation = Conversation(system="s")
    conversation.select(None, follow_up=False, now=0.0)
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select(None, follow_up=True, now=5.0)
    assert asked(conversation) == ["Quel temps demain ?"]  # a guest can go on talking
    conversation.add("Et après-demain ?", "Du soleil.")
    conversation.select("prf_a", follow_up=True, now=10.0)
    assert asked(conversation) == ["Et après-demain ?"]  # the last one only
    conversation.select(None, follow_up=False, now=60.0)
    assert asked(conversation) == []


def test_before_anyone_enrols_every_turn_shares_the_household_thread() -> None:
    conversation = Conversation(system="s")
    conversation.add("Quel temps demain ?", "Il pleuvra.")  # no select: as before M3
    conversation.select(SHARED, follow_up=False, now=60.0)
    assert asked(conversation) == ["Quel temps demain ?"]


def test_after_a_turn_with_no_answer_a_follow_up_gets_nothing_older() -> None:
    # A failed or empty answer was heard to the end (an apology): the exchange before
    # it, maybe another member's, is not the one the room has just heard.
    for answer in ("", None):
        conversation = Conversation(system="s")
        conversation.select("prf_a", follow_up=False, now=0.0)
        conversation.add("Quel temps demain ?", "Il pleuvra.")
        conversation.select("prf_c", follow_up=False, now=300.0)
        if answer is not None:
            conversation.add("Mets un minuteur.", answer)
        conversation.select("prf_b", follow_up=True, now=305.0)
        assert asked(conversation) == [] and not conversation.heard_from_another


def test_after_their_own_failed_turn_a_member_follows_up_in_their_own_thread() -> None:
    conversation = Conversation(system="s")
    conversation.select("prf_a", follow_up=False, now=0.0)
    conversation.add("Quel temps demain ?", "Il pleuvra.")
    conversation.select("prf_a", follow_up=False, now=10.0)
    conversation.add("Et après-demain ?", "")  # the model failed: nothing kept
    conversation.select("prf_a", follow_up=True, now=15.0)
    assert asked(conversation) == ["Quel temps demain ?"]
    assert not conversation.heard_from_another
