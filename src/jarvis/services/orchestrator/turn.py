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

With `memory`, the facts most related to the question go with it, in a `<data>` block
too (empty when Jarvis knows nothing). Requests to remember or to forget are carried out
by the orchestrator itself, through the registry; the model only words the fact to
remember (ticket P-06). With `now`, the household's date and time follow, in a clock block
(M1-12). A data block the model copies into its answer is never spoken.

With memory, the model's text is checked sentence by sentence before it is spoken. A
sentence that claims to remember ("Je m'en souviendrai.", `memory.claim_words`) when
nothing was stored, to have forgotten ("J'ai oublié…") when nothing was deleted, or to have
started a timer ("Je vous rappellerai…", M1-01b) when none was started, is not said: Jarvis
says instead what it did not do, and how to ask.
It never stores the fact itself: the model words plain news as a fact too, and only what
the family asked to remember is kept. In Ben's session, "Peux-tu te rappeler que mon chat
s'appelle…" got "Je m'en souviendrai." and nothing was stored; the model then imitated
that answer and announced the weather without calling the tool.
A call to remember that was not offered (copied from the history) is set aside: alone, it
gets the same message; given back to the model, it got "C'est entendu, …" (M1-07 session).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar
from zoneinfo import ZoneInfo

from jarvis.services.fast_intents.forget import FORGET_TOOL, forget_request
from jarvis.services.fast_intents.grammar import match as fast_match
from jarvis.services.fast_intents.grammar import parse_duration, words
from jarvis.services.fast_intents.remember import (
    REMEMBER_TOOL,
    asks_to_remember,
    remember_request,
)
from jarvis.services.fast_intents.speech import RENDERERS
from jarvis.services.memory.extract import fact_to_remember
from jarvis.services.memory.recall import data_json, facts_block, recall
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.conversation import Conversation
from jarvis.services.tool_hub.manifest import ToolManifest
from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.services.tool_hub.registry import APPROVAL_ASKED, STOPPED, ToolRegistry
from jarvis.shared.clock import local_time
from jarvis.shared.engines import ChatMessage, LLMClient, ToolCallRequest, ToolSpec
from jarvis.shared.events import Role, ToolCall, ToolStatus
from jarvis.shared.i18n import mentions, t
from jarvis.shared.sentences import SentenceSplitter

MAX_ROUNDS = 3  # the last one offers no tools: the model must answer
TEMPERATURE = 0.15  # Mistral's recommendation for Small 3.2; 0.4 skipped tool calls (P-05)

log = logging.getLogger(__name__)


def data_block(source: str, outcome: ToolOutcome, *, with_data: bool = True) -> str:
    """A tool result as data for the model; its content cannot close the block."""
    content: dict[str, object] = {"status": outcome.status, "summary": outcome.summary}
    if with_data:
        content["data"] = outcome.data
    body = data_json(content)
    return f'<data source="{source}" status="{outcome.status}" untrusted="true">\n{body}\n</data>'


class MarkupFilter:
    """Drops the tags of the model's own markup that leak into an answer: a thought or a
    call written as text ("<thought >", "<call:shoppinglistclear/></call>", M3-10's
    traps), which the speech synthesizer would read. A thought's tags go, each for a space,
    the words between them are said: the thought gemma4 wrote was never closed, and its
    words were the answer, so a closed thought is said too rather than held to its end.
    A `<tool_call>` block, whose body is a call, goes whole (`DataBlockFilter`). Any other
    tag ("<b>") is said as before. A tag split across pieces waits for its ">"; one still
    open at the end, or longer than 80 characters, is said as it came. A ">" inside a
    tag's arguments ends it there: the rest is said. Each tag dropped is logged by name,
    never its arguments.

    A call written as text (a `call` or `tool_call` tag) did not happen: what follows it
    would claim it did ("La liste est vide."). From the tag's opening on, however long
    its arguments, nothing more is said (nor a tag left open just before it), and
    `called` tells the turn, which asks the model again with its tools.

    A thought's opening with no ">" in the first 80 characters is the model's reasoning
    written out ("<thought Thinking Process: 1. …", M3-10's traps): nothing is said until
    a closing thought tag or Gemma's `<channel|>`, nothing at all if none comes."""

    _NAMES = ("thought", "thinking", "think", "tool_call", "call")
    _LONGEST = 80  # a tag held longer than this is no markup tag: said
    _TAG = re.compile(
        # The whole tag bounded as the hold is, and spaces only where the hold skips
        # them, so the result never depends on the cut.
        rf"<(?=[^<>]{{0,{_LONGEST - 1}}}>) *(?:/ *)?"
        r"(thought|thinking|think|tool_call|call)\b[^<>]*>",
        re.IGNORECASE,
    )

    # A call tag's opening, whatever follows: "<callage>" is no call ("\b" would match
    # "<call" at the end of a piece, before "age>" comes).
    _CALL_OPEN = re.compile(r"< *(?:/ *)?(tool_call|call)(?=\W)", re.IGNORECASE)
    _THOUGHT_OPEN = re.compile(r"< *(?:thought|thinking|think)(?=\s)", re.IGNORECASE)
    _THOUGHT_END = re.compile(r"< ?/ ?(?:thought|thinking|think) ?>|<channel\|>", re.IGNORECASE)
    _END_HOLD = 16  # longer than any end of a thought or call opening, cut in two

    def __init__(self) -> None:
        self._held = ""
        self.called = False  # a call was written as text: nothing more is said
        self.opened = False  # …from its opening tag, not a stray closing one
        self._spoke = False  # words were said before: a closing tag then ends nothing
        self.thinking = False  # inside a thought written out: nothing is said
        self.thought = False  # a thought was written out in this round

    def feed(self, text: str) -> str:
        if self.called:
            return ""
        rest, self._held = self._held + text, ""
        if self.thinking:
            end = self._THOUGHT_END.search(rest)
            call = self._CALL_OPEN.search(rest[: end.start()] if end else rest)
            if call is not None:
                # A call written inside the reasoning: as one written outside it.
                log.info("model markup not spoken: %s", call.group(1).lower())
                self.called = True
                self.opened = "/" not in call.group(0) or not self._spoke
                return ""
            if end is None:
                self._held = rest[-self._END_HOLD :]
                return ""
            self.thinking, rest = False, rest[end.end() :]
        thought = self._written_out(rest)
        if thought is not None:  # a call before it ends the round there, as ever
            said = self._plain(rest[:thought])
            said, self._held = said + self._held, ""
            if self.called:
                return said
            log.info("model markup not spoken: thought written out")
            self.thinking = self.thought = True
            return said + self.feed(rest[thought:])
        return self._plain(rest)

    def _written_out(self, rest: str) -> int | None:
        """Where a thought written out begins: an opening with no ">" in the bound."""
        for opening in self._THOUGHT_OPEN.finditer(rest):
            window = rest[opening.start() : opening.start() + self._LONGEST + 1]
            if ">" not in window and len(rest) - opening.start() > self._LONGEST:
                return opening.start()
        return None

    def _plain(self, rest: str) -> str:
        opening = self._CALL_OPEN.search(rest)
        if opening is not None:
            names = [tag.group(1).lower() for tag in self._TAG.finditer(rest)]
            if not any(tag.start() == opening.start() for tag in self._TAG.finditer(rest)):
                names.append(opening.group(1).lower())  # longer than a tag: still a call
            log.info("model markup not spoken: %s", ", ".join(names))
            self.called = True
            before = rest[: opening.start()]
            start = before.rfind("<")
            if start != -1 and ">" not in before[start:] and self._may_open(before[start:]):
                before = before[:start]  # a tag left open just before the call
            said = self._TAG.sub(" ", before)
            self.opened = "/" not in opening.group(0) or not (self._spoke or said.strip())
            return said
        # Held from the first "<" that may still open a tag: "<thought Si 3 < 5" waits
        # for `_written_out` to decide, however the answer is cut.
        start = next(
            (
                index
                for index in range(max(0, len(rest) - self._LONGEST), len(rest))
                if rest[index] == "<" and ">" not in rest[index:] and self._may_open(rest[index:])
            ),
            -1,
        )
        if start != -1:
            rest, self._held = rest[:start], rest[start:]
        tags = [tag.group(1).lower() for tag in self._TAG.finditer(rest)]
        if tags:
            log.info("model markup not spoken: %s", ", ".join(tags))
        said = self._TAG.sub(" ", rest)
        self._spoke = self._spoke or bool(said.strip())
        return said

    def withhold(self) -> None:
        """A call block was written (`DataBlockFilter`): nothing more is said."""
        self.called = self.opened = True

    def flush(self) -> str:
        held, self._held = self._held, ""
        return "" if self.called or self.thinking else held

    def _may_open(self, tail: str) -> bool:
        if len(tail) > self._LONGEST:
            return False
        body = tail[1:].lstrip("/ ").casefold()
        return any(name.startswith(body) or body.startswith(name) for name in self._NAMES)


class _Repeat:
    """What a round asked again repeats of the round before ("Je regarde l'heure."), not
    said twice. Compared without spaces; from the first difference on, everything is
    said, from the start of the sentence it is in."""

    _ENDS = ".!?…"

    def __init__(self, said: str) -> None:
        self._left = "".join(said.split())
        self._pending = ""  # the sentence matched so far, said if it turns out new
        self._apart = bool(self._left)  # the first words said after it: a space before
        self.repeated = False  # something already said came again: the round said it

    def feed(self, text: str) -> str:
        if self._left:
            text = self._skip(text)
        if self._apart and text.strip():
            self._apart = False
            return text if text[0].isspace() else f" {text}"
        return text

    def _skip(self, text: str) -> str:
        for index, char in enumerate(text):
            if char.isspace():
                self._pending += char
                continue
            if char.casefold() != self._left[0].casefold():  # "je" for "Je"
                said, self._left, self._pending = self._pending + text[index:], "", ""
                return said
            self.repeated = True
            self._left = self._left[1:]
            self._pending = "" if char in self._ENDS else self._pending + char
            if not self._left:
                return text[index + 1 :]
        return ""


class DataBlockFilter:
    """Drops the data blocks the model copies into its answer: they are never spoken, nor
    a rule block (`<rule>`, M3-09), nor a call written as text (`<tool_call>`), nor the
    tags of its own markup (`MarkupFilter`). A block closes only on its own tag: a
    "</rule>" in a web page never ends a data block (and `data_json` escapes it anyway).

    The tool-calling suite with the clock (M1-12): "On est bien mardi aujourd'hui ?" got
    the clock block back, word for word, before the answer. A block opens with "<data",
    "<rule" or "<tool_call" followed by a space or ">", in any case, and closes with its
    own closing tag ("</data>", "</rule>", "</tool_call>"). Text that may begin a block
    ("<", "<da") waits for the next piece; an unclosed block is dropped to the end. A
    dropped call block is logged by name, as a markup tag is. Not handled, as the model
    has never written them: nested blocks; a closing tag without its opening tag, which
    is spoken (but "</tool_call>" is a markup tag); and "< tool_call>" or
    "<tool_call:name>", whose tags only are dropped.
    """

    _OPEN = re.compile(r"<(data|rule|tool_call)[\s>]", re.IGNORECASE)
    _CLOSE: ClassVar[dict[str, re.Pattern[str]]] = {
        "data": re.compile(r"</data\s*>", re.IGNORECASE),
        "rule": re.compile(r"</rule\s*>", re.IGNORECASE),
        "tool_call": re.compile(r"</tool_call\s*>", re.IGNORECASE),
    }
    _OPENINGS = ("<data ", "<rule ", "<tool_call ")  # what a held tail may be the start of
    _HOLD_CLOSE = 16  # longer than "</tool_call >": a split closing tag is kept

    def __init__(self) -> None:
        self._held = ""
        self._inside = False
        self._tag = "data"  # the open block's: only its own closing tag ends it
        self._markup = MarkupFilter()
        self._call_at: int | None = None

    @property
    def called(self) -> bool:
        """A call was written as text (`MarkupFilter`): the turn asks again."""
        return self._markup.called

    @property
    def opened(self) -> bool:
        """The call written as text opened a tag: a stray "</call>" ends no request."""
        return self._markup.opened

    @property
    def thought(self) -> bool:
        """A thought was written out in the round (`MarkupFilter`), never said."""
        return self._markup.thought

    @property
    def unfinished(self) -> bool:
        """The round ended inside a thought written out: no answer came after it."""
        return self._markup.thinking

    def feed(self, text: str) -> str:
        """The text to say now, without any data block."""
        outside = self._outside(text)
        if self._call_at is None:
            return self._markup.feed(outside)
        # A call block: what came before it is said, nothing after it (nor a tag that
        # was still open before it).
        said = self._markup.feed(outside[: self._call_at])
        self._call_at = None
        self._markup.withhold()
        return said

    def _outside(self, text: str) -> str:
        """The text outside data, rule and call blocks, a possible opening held back;
        where the first call block began goes to `_call_at`."""
        rest, self._held, said = self._held + text, "", []
        while rest:
            if self._inside:
                closing = self._CLOSE[self._tag].search(rest)
                if closing is None:
                    self._held = rest[-self._HOLD_CLOSE :]
                    break
                rest, self._inside = rest[closing.end() :], False
                continue
            opening = self._OPEN.search(rest)
            if opening is None:
                tail = rest.casefold()
                keep = max(
                    (
                        n
                        for opening in self._OPENINGS
                        for n in range(len(opening) - 1, 0, -1)
                        if tail.endswith(opening[:n])
                    ),
                    default=0,
                )
                said.append(rest[: len(rest) - keep])
                self._held = rest[len(rest) - keep :]
                break
            said.append(rest[: opening.start()])
            self._tag = opening.group(1).lower()
            if self._tag == "tool_call":  # the trap measure still sees it
                log.info("model markup not spoken: %s", self._tag)
                if self._call_at is None:
                    self._call_at = len("".join(said))
            rest, self._inside = rest[opening.end() :], True
        return "".join(said)

    def flush(self) -> str:
        """What was held back at the end of the answer; nothing of an unclosed block."""
        held = "" if self._inside else self._held
        self._held, self._inside = "", False
        return self._markup.feed(held) + self._markup.flush()


NOT_OFFERED = "tool not offered"  # a copied call set aside, in the turn log only


def clock_block(now: datetime) -> str:
    """The household's date and time, as data, in the shape of the `time.now` tool.

    `now` carries the household's zone (a `ZoneInfo`, or `ValueError`). Ben's voice session
    (M1-07): without the date, the model gave ages off by one or two years and said
    "Il est 10:53." without the tool.
    """
    zone = now.tzinfo
    if not isinstance(zone, ZoneInfo):
        raise ValueError(f"the clock needs the household's ZoneInfo, got {zone!r}")
    body = json.dumps(local_time(now, zone), ensure_ascii=False)
    return f'<data source="clock">\n{body}\n</data>'


def rule_block(rule: str) -> str:
    """A rule of Jarvis's own for this answer (M3-09), in a tag of its own: never a data
    block, and nothing the speech-to-text writes."""
    return f'<rule source="jarvis">\n{rule}\n</rule>'


CLEAR_TOOL = "list_clear"
TIMER_TOOL = "timer_start"
ALARM_TOOL = "alarm_set"
REMINDER_TOOL = "reminder_set"


@dataclass(frozen=True)
class _Claim:
    """An action the model may claim without having done it (P-06, M1-01b).

    `tool` makes it true; `words` claim it; `after_naming` claim it too once the action is
    named in the question or the answer (`names`): "C'est fait.", "Le nom de votre chat est
    oublié."; `instead` is what Jarvis says when the tool did not succeed in the turn.
    `offers` are longer phrases that only offer the action, as questions: "Souhaitez-vous
    que je lance un minuteur ?" claims nothing (M1-15). `true_after` are other tools after
    which the words are true: "je vous réveillerai à 6 h 30" after listing the alarms
    (M2-06), "je vous le rappellerai" after a timer as after a reminder (M2-07).
    """

    tool: str
    words: str
    instead: str
    names: str | None = None
    true_after: tuple[str, ...] = ()
    after_naming: tuple[str, ...] = ()
    offers: str | None = None
    # A key whose phrases the request must hold for `words` to count: "la liste a été
    # vidée" answers "est-elle vide ?" truly after a clear in an earlier turn (M3-06).
    asked_by: str | None = None
    # Jarvis's own question that makes the next request one for the action, as if it named
    # it: "Quelle liste dois-je vider ?" then "Les courses." (M3-06).
    asked_before: str | None = None
    # Longer phrases inside which `asked_by` and `names` do not count: "elle est vide, la
    # liste ?" asks about the list, not to empty it.
    not_when: str | None = None
    # Longer phrases inside which `names` does not count for telling the claim untrue
    # beside other calls (M3-06): "n'oublie pas de me rappeler" asks a reminder, yet a
    # "C'est fait." with no call at all is still a false memory claim.
    not_told_when: str | None = None
    # What is said beside other calls when this claim's own tools did not run; by default
    # `instead` with "_beside": "Je n'ai réglé aucune alarme."
    beside: str | None = None
    # Tools that also make the claim true beside other calls, unless the request names the
    # action (`names`): "C'est parti pour le rappel" beside the reminder asked, while
    # "minuteur lancé" beside a reminder is false when a timer was asked (M3-06).
    true_unless_named: tuple[str, ...] = ()
    # Told beside other calls whatever the request's words ("minuteur lancé" beside a list
    # add, after "préviens-moi dans dix minutes"); and, in a later round, true by its own
    # tools only, `true_unless_named` aside ("minuteur lancé" after a reminder, M2-07).
    always_told: bool = False
    # Words said for anything ("c'est parti pour", as on main): never said when no call
    # acts, but specific, and told beside other calls, only after a request that names
    # the action or holds a duration ("préviens-moi dans dix minutes", M3-06).
    generic: bool = False
    # Longer phrases of other claims inside which `words` do not count, each with the
    # phrases the request must hold for that: "c'est parti pour vider la liste" after
    # "vide la liste…" is the list's claim, not a timer's (M3-06).
    outranked_by: tuple[tuple[str, str], ...] = ()


# The timer first: "Je note : je vous rappellerai…" is about a timer, not about memory.
# A list before memory: "C'est supprimé" after "supprime la liste" is about the list.
_CLAIMS = (
    _Claim(
        TIMER_TOOL,
        "timer.claim_words",
        "timer.not_started",
        offers="timer.offer_words",
        names="timer.asked_words",
        true_unless_named=(REMINDER_TOOL,),
        always_told=True,
    ),
    # "C'est parti pour" is Jarvis's own phrase for anything (French only, as on main):
    # beside other calls, a timer claim only after a timed request (M3-06).
    _Claim(
        TIMER_TOOL,
        "timer.claim_generic_words",
        "timer.not_started",
        offers="timer.offer_words",
        names="timer.asked_words",
        true_unless_named=(REMINDER_TOOL,),
        generic=True,
        outranked_by=(("list.clear_claim_words", "list.clear_asked_words"),),
    ),
    # "Je vous le rappellerai": true after a reminder or a timer; "minuteur lancé" after a
    # reminder is still false (review of M2-07).
    _Claim(
        REMINDER_TOOL,
        "reminder.claim_words",
        "timer.not_started",
        offers="timer.offer_words",
        true_after=(TIMER_TOOL,),
        beside="reminder.not_set_beside",
    ),
    _Claim(
        ALARM_TOOL,
        "alarm.claim_words",
        "alarm.not_set",
        offers="alarm.offer_words",
        true_after=("alarm_list",),
    ),
    # "Je règle votre réveil" after a listing alone is still false (review of M2-08).
    _Claim(ALARM_TOOL, "alarm.claim_now_words", "alarm.not_set", offers="alarm.offer_words"),
    # Only `list.clear` empties a list, after the person's yes (M3-06).
    _Claim(
        CLEAR_TOOL,
        "list.clear_claim_words",
        "list.not_cleared",
        names="list.clear_words",
        after_naming=("memory.done_words", "memory.forget_done_words", "list.clear_claim_words"),
        asked_by="list.clear_asked_words",
        asked_before="list.which_list_clear_words",
        not_when="list.empty_state_words",
    ),
    # "N'oublie pas de me rappeler…" asks a reminder, not to remember (M2-07).
    _Claim(
        REMEMBER_TOOL,
        "memory.claim_words",
        "memory.not_saved",
        names="memory.remember_words",
        after_naming=("memory.done_words", "memory.remember_done_words"),
        not_told_when="reminder.ask_words",
    ),
    # "Efface la liste" asks to empty a list, not to forget a fact (M3-06).
    _Claim(
        FORGET_TOOL,
        "memory.forget_claim_words",
        "memory.not_forgotten",
        names="memory.forget_words",
        after_naming=("memory.done_words", "memory.forget_done_words"),
        not_told_when="list.clear_words",
    ),
)


@dataclass(frozen=True)
class _Match:
    """One claim a sentence makes (M3-06): what to say after the results of the calls
    that did act when its own tools did not run (`beside`), those tools, and whether the
    person asked for that very action (`told`)."""

    beside: str
    tools: frozenset[str]
    told: bool


@dataclass(frozen=True)
class _Claimed:
    """The false claims found in a sentence: what to say instead when no call acts (the
    first specific one's message), and each claim it makes."""

    instead: str
    beside: str  # the same claim's message beside other calls, told once a turn
    matches: tuple[_Match, ...]


def _duration_first(said: list[str], lang: str) -> bool:
    """Whether `said` begins with a duration ("dix minutes pour les pâtes")."""
    return any(parse_duration(said[:n], lang) is not None for n in range(1, min(len(said), 6) + 1))


def _holds_duration(text: str, lang: str) -> bool:
    """Whether `text` holds a duration somewhere ("préviens-moi dans dix minutes")."""
    said = words(text)
    return any(_duration_first(said[i:], lang) for i in range(len(said)))


def _untrue(found: list[_Match], requests: list[ToolCallRequest]) -> list[str]:
    """The messages to say after the results, once each: the claims the person asked for
    whose tools were not called. Asked for both, "J'ai effacé la liste" with only the
    clear also tells that no fact was forgotten."""
    called = {request.name for request in requests}
    untrue = [match.beside for match in found if match.told and not match.tools & called]
    return list(dict.fromkeys(untrue))


# After a false claim, how much more text the stream may bring, in the deltas after the one
# that ended the claim, without a new call: a model that keeps talking is not about to
# call, and the truth is said without waiting.
CLAIM_DRAIN_CHARS = 200

# The summary of a call not run because a call before it in the round waits for its yes.
WAITS_FOR_A_YES = "not run: a call before it waits for its confirmation"
WAITS_FOR_A_PARENT = "not run: a call before it waits for a parent's approval"


class Turn:
    def __init__(
        self,
        llm: LLMClient,
        conversation: Conversation,
        *,
        registry: ToolRegistry | None,
        conversation_id: str,
        profile_id: str | None = None,
        role: Role | None = None,
        memory: FactStore | None = None,
        max_rounds: int = MAX_ROUNDS,
        temperature: float = TEMPERATURE,
        now: Callable[[], datetime] | None = None,
        assistant_name: str = "",
        ask_who: bool = False,
        confirm: bool = False,
    ) -> None:
        """`now`: the household's local time, sent with the question (M1-12).
        `assistant_name`: left out when the fast path reads a request (M2-04).
        `profile_id` and `role`: the speaker (M3-04). `policy` reads the role from the
        profile when there is one; `role` counts only without it (a guest, close voices),
        and None keeps `policy`'s default (nobody enrolled). `ask_who`: the speaker could
        not be identified (a voice not recognised, too short, close to another): a call
        `policy` denies then asks "qui me parle ?" instead of refusing (M3-04). `confirm`:
        the person can answer "je confirme ?" (a follow-up window): an irreversible call is
        restated and waits for the yes, without the model (M3-06)."""
        self._now = now
        self._assistant_name = assistant_name
        self._fast: str | None = None
        self._llm = llm
        self._conversation = conversation
        self._registry = registry
        self._conversation_id = conversation_id
        self._profile_id = profile_id
        self._role = role
        self._memory = memory
        self._max_rounds = max_rounds
        self._temperature = temperature
        self._said: list[str] = []
        self._trace: list[ChatMessage] = []
        self._calls: list[tuple[ToolCallRequest, ToolOutcome]] = []
        self._left_out = 0  # the copied calls set aside, in `_calls` but never made
        self._wrote_call = False  # the turn ended on a call written as text, none made
        self._asked_at: int | None = None  # the calls made when asked again for one
        self._unmade = False  # a call written as text that could not be asked again
        self._thought = False  # a thought written out this turn: never silent after it
        self._unfinished = False  # the last round ended inside reasoning: told
        self._results_at = 0  # where `_said` stood once the last results were in
        self._ask_who = ask_who
        self._asked_who = False
        self._confirm = confirm
        self._awaiting: tuple[ToolCallRequest, ToolCall] | None = None

    @property
    def asked_who(self) -> bool:
        """Whether the turn asked who is speaking: the request waits for the answer."""
        return self._asked_who

    @property
    def awaiting(self) -> tuple[ToolCallRequest, ToolCall] | None:
        """The call restated for the person's yes, as the model asked it and as `policy`
        holds it (M3-06): the interface runs it on the yes, through the registry."""
        return self._awaiting

    @property
    def answer(self) -> str:
        """Everything said in this turn, for the conversation history."""
        return " ".join("".join(self._said).split())

    @property
    def calls(self) -> tuple[tuple[ToolCallRequest, ToolOutcome], ...]:
        """Each tool call of this turn with its outcome, for the turn log (P-08)."""
        return tuple(self._calls)

    @property
    def fast_intent(self) -> str | None:
        """The tool the fast path called without the model, for the turn log (M2-04)."""
        return self._fast

    @property
    def trace(self) -> tuple[ChatMessage, ...]:
        """The tool calls of this turn, each round followed by its results in short."""
        return tuple(self._trace)

    async def reply(self, question: str, lang: str) -> AsyncIterator[str]:
        """The text to speak, as it comes."""
        self._wrote_call, self._asked_at, self._unmade = False, None, False
        self._thought = self._unfinished = False
        before, said_at, calls_at = self._made, len(self._said), len(self._calls)
        self._results_at = said_at  # what was said once the last results were in
        # Closed at once with the reply (a barge-in), the model's stream with it.
        async with aclosing(self._reply(question, lang)) as pieces:
            async for piece in pieces:
                yield piece
        silent = not "".join(self._said[said_at:]).strip()
        unmade = self._wrote_call and (self._made in (before, self._asked_at) or self._unmade)
        if unmade or (silent and self._wrote_call):
            # The model wrote a call as text, asked again or not, and none was made
            # (since it was asked again): never silent, never the claim after it (rule 8).
            yield self._say(self._apart(t("tool.failed", lang)))
        elif self._unfinished or (self._quiet and self._thought):
            # Reasoning, and no answer after it: told, never silent nor a promise ("Je
            # regarde."). A read answers nothing by itself: unanswered, it failed. After
            # actions all done, never "it failed" (it would be done twice); an action not
            # done already said so in its own words.
            made = [(r, o) for r, o in self._calls[calls_at:] if o.summary != NOT_OFFERED]
            acts = [o for r, o in made if self._acts_on(r)]
            if not made or (not acts and (self._quiet or self._unfinished)):
                yield self._say(self._apart(t("tool.failed", lang)))
            elif (
                self._quiet
                and all(outcome.status is ToolStatus.DONE for outcome in acts)
                and not all(outcome.speech for outcome in acts)  # else each said it
            ):
                yield self._say(self._apart(t("tool.done", lang)))

    @property
    def _quiet(self) -> bool:
        """Nothing said since the last results were in (or since the question)."""
        return not "".join(self._said[self._results_at :]).strip()

    def _acts_on(self, request: ToolCallRequest) -> bool:
        tool = self._registry.tool(request.name) if self._registry is not None else None
        return tool is not None and tool.side_effect != "none"

    @property
    def _made(self) -> int:
        """The calls made or refused this far, without the copied ones set aside."""
        return len(self._calls) - self._left_out

    async def _reply(self, question: str, lang: str) -> AsyncGenerator[str, None]:
        direct = await self._fast_intent(question, lang)
        if direct is not None:
            before = len(self._calls)
            async for piece in self._run_direct(direct, lang):
                yield piece
            if len(self._calls) > before:  # done, said or not: never asked twice
                return
            self._fast = None  # data the fast path cannot say: the model answers (M2-05)
        messages = self._conversation.messages(question, self._context(question, lang))
        specs = (
            await self._registry.offered(
                self._profile_id, question, lang, keep=self._conversation.recent_tools()
            )
            if self._registry
            else []
        )
        if self._conversation.heard_from_another:
            # The exchange sent along is another speaker's (M3-04): "Oui, note-le" must
            # not let the model store their words as this speaker's. What this speaker
            # states in their own words was already kept by the fast path.
            specs = [spec for spec in specs if spec.name != REMEMBER_TOOL]
        checked = False
        told: set[str] = set()  # the claims told untrue this turn, never twice
        asked_for_the_call = False  # a call written as text asks again once
        asked_after_thought = False  # so does a round of reasoning alone
        unsaid = ""  # said before a call written as text: not said again when asked again
        # A halt during the turn (a round, or the model writing the next) stops it, a
        # call cut or not (M3-07).
        halts = self._registry.halts if self._registry is not None else 0
        made_at = self._made
        for round_index in range(self._max_rounds):
            if self._made != made_at:  # results came in the round before
                self._results_at, made_at = len(self._said), self._made
            offered = specs if round_index < self._max_rounds - 1 else []
            round_text: list[str] = []
            requests: list[ToolCallRequest] = []
            # With memory, whole sentences only, each checked for a false claim.
            splitter = SentenceSplitter() if self._memory is not None else None
            claimed: _Claimed | None = None  # a false claim, never said
            found: list[_Match] = []  # every claim of the round's sentences
            after_claim = 0  # characters streamed since the claim, or its last call
            calls_seen = 0  # the calls collected when `after_claim` was last reset
            blocks = DataBlockFilter()
            repeat, unsaid = _Repeat(unsaid), ""
            after_call = 0  # characters streamed since a call written as text
            # Asked again for its call, a round is said only once it makes one: "La liste
            # est vide." without it would be the claim again (rule 8).
            holding, held = self._made == self._asked_at, list[str]()
            stream = self._llm.stream_chat(messages, offered, temperature=self._temperature)
            try:
                async for delta in stream:
                    if claimed:
                        # Nothing more is said, but the round's calls still come: "C'est
                        # fait." streamed before its very call is not said, and the call
                        # runs, or waits for its yes (M3-06). Its sentences are still
                        # checked: "Je lance le minuteur. C'est noté." claims two actions.
                        if delta.tool_call is not None and offered:
                            requests.append(delta.tool_call)
                        if delta.text and splitter is not None:
                            for sentence in splitter.feed(blocks.feed(delta.text)):
                                if more := self._claimed(sentence, question, round_text, lang):
                                    found.extend(more.matches)
                        if len(requests) > calls_seen:
                            after_claim, calls_seen = 0, len(requests)
                        after_claim += len(delta.text or "")
                        if after_claim > CLAIM_DRAIN_CHARS:
                            break
                    elif delta.text and blocks.called:
                        # Never said: the round is asked again, without waiting for its
                        # end unless it calls a tool.
                        after_call += len(delta.text)
                        if after_call > CLAIM_DRAIN_CHARS and not requests:
                            break
                    elif delta.text and (piece := repeat.feed(blocks.feed(delta.text))):
                        if splitter is None:
                            round_text.append(piece)
                            if holding:
                                held.append(piece)
                            else:
                                yield self._say(piece)
                            continue
                        for sentence in splitter.feed(piece):
                            if claimed:  # the rest of the piece: checked, never said
                                if more := self._claimed(sentence, question, round_text, lang):
                                    found.extend(more.matches)
                                continue
                            if claimed := self._claimed(sentence, question, round_text, lang):
                                found.extend(claimed.matches)
                                calls_seen = len(requests)
                                continue
                            round_text.append(f"{sentence}\n")
                            if holding:
                                held.append(f"{sentence}\n")
                            else:
                                yield self._say(f"{sentence}\n")
                    elif delta.tool_call is not None and offered:
                        # Without tools (the last round, or a round asked again without
                        # them), a call is dropped, as Ollama does, and not logged.
                        requests.append(delta.tool_call)
            finally:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()
            rest = repeat.feed(blocks.flush())
            if splitter is None and rest:
                round_text.append(rest)
                if holding:
                    held.append(rest)
                else:
                    yield self._say(rest)
            last = [] if splitter is None else [*splitter.feed(rest), *splitter.flush()]
            for sentence in last:
                if claimed:  # checked, never said
                    if more := self._claimed(sentence, question, round_text, lang):
                        found.extend(more.matches)
                    continue
                if claimed := self._claimed(sentence, question, round_text, lang):
                    found.extend(claimed.matches)
                    continue
                round_text.append(f"{sentence}\n")
                if holding:
                    held.append(f"{sentence}\n")
                else:
                    yield self._say(f"{sentence}\n")
            # Asked again for its call, a round that makes none ends the turn: a round
            # without tools after it could only answer in words, the claim included. A
            # stray "</call>" alone requested nothing: what came before it is the answer.
            waiting = self._made == self._asked_at
            self._wrote_call = ((blocks.called and blocks.opened) or waiting) and not requests
            # One that could not be asked again stays unmade through the round after it.
            self._wrote_call = self._wrote_call or (self._unmade and not requests)
            self._unfinished = blocks.unfinished and not requests
            if claimed and not self._acts(requests, offered):
                self._wrote_call = self._unfinished = False  # the claim's message says it
                if claimed.beside not in told:  # else said in an earlier round
                    yield self._say(self._apart(t(claimed.instead, lang)))
                return
            # Beside other calls that act, each claim the person asked for whose own tool
            # is not called is told, after their results (reviews of M3-06 PR 3): "C'est
            # noté" beside a timer, in the same sentence or after it.
            untrue = [key for key in _untrue(found, requests) if key not in told]
            told.update(untrue)
            if (
                (self._wrote_call or self._unfinished)
                and self._registry is not None
                and self._registry.halts != halts
            ):
                self._wrote_call = self._unfinished = False  # stopped: nothing to say
                return
            if (
                self._wrote_call
                and offered
                and not asked_for_the_call
                and round_index + 1 < self._max_rounds - 1  # the next round has tools
            ):
                # A call written as text, and none made (Ben's decision, 2026-12-28):
                # the model meant one. Asked once more with the same tools, it makes a
                # real call, which `policy` decides like any other. What it said before
                # the tag is not said twice.
                log.info("a call written as text: asked again with the tools")
                asked_for_the_call, self._asked_at = True, self._made
                unsaid = "".join(round_text)
                continue
            # Spaces alone (a dropped tag, without memory) are no answer either; words
            # already said before a call written as text are one.
            said_nothing = not "".join(round_text).strip() and not repeat.repeated
            self._thought = self._thought or blocks.thought
            if (
                blocks.thought
                and (blocks.unfinished or said_nothing)
                and not requests
                and offered
                and not asked_after_thought
                # A call inside it, or a round asked again for its call (`waiting`): the
                # way of a call written as text (PR 115).
                and not self._wrote_call
            ):
                # Reasoning with no answer after it, written out and never said: it was
                # heading somewhere, often to a call. Asked once more with the same tools
                # (none if the next round is the last); words without a call are an answer
                # here, said as they come; what was said before the reasoning is not said
                # twice.
                log.info("a thought written out alone: asked again")
                asked_after_thought = True
                unsaid = "".join(round_text)
                continue
            if not requests and said_nothing and offered and not waiting:
                # Nothing at all: Ollama drops a call to a tool it was not given (P-06).
                # Ask once more, without tools, so that the model answers in words. A call
                # written as text stays unmade: after the answer, that is told.
                specs, self._unmade = [], self._unmade or self._wrote_call
                continue
            if not requests or self._registry is None:
                return
            requests = self._set_aside(requests, offered)
            if not requests:
                if waiting:  # copied calls alone: still none made
                    self._wrote_call = True
                    return
                if round_index == 0:
                    yield self._say(self._apart(t("memory.not_saved", lang)))
                elif said_nothing:
                    # A copied call instead of the answer to the data: ask again, no tools.
                    specs = []
                    continue
                return  # after the answer to the data, the copied call is left out
            if holding:
                # Asked again for its call: what the round said is said beside a call to
                # a tool offered, never beside one that does not exist (rule 8).
                names = {spec.name for spec in offered}
                if not any(request.name in names for request in requests):
                    for request in requests:  # kept in the turn log, as in any round
                        failed = ToolOutcome(ToolStatus.FAILED, NOT_OFFERED)
                        self._calls.append((request, failed))
                        self._left_out += 1
                    self._wrote_call = True
                    return
                for piece in held:
                    yield self._say(piece)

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
            ran: list[tuple[ToolManifest | None, ToolOutcome]] = []
            offered_names = {spec.name for spec in offered}
            for request in requests:
                if request.name not in offered_names:
                    # Copied from the history, or held back by `offered_when`: never run.
                    tool, outcome = None, ToolOutcome(ToolStatus.FAILED, NOT_OFFERED)
                elif registry.halts != halts:
                    # "Stop everything" cut a call of this round: the rest is not run, as
                    # each call is made after the halt and `policy` would not refuse it.
                    tool = registry.tool(request.name)
                    outcome = ToolOutcome(ToolStatus.FAILED, STOPPED)
                elif self._confirm and any(o.awaiting is not None for _, o in ran):
                    # After a call that waits for its yes: never run before it, as the
                    # yes would then undo it ("vide la liste et ajoute du lait", M3-06).
                    tool = registry.tool(request.name)
                    outcome = ToolOutcome(ToolStatus.FAILED, WAITS_FOR_A_YES)
                elif any(o.summary == APPROVAL_ASKED for _, o in ran):
                    # After a call asked of the parents (M3-08): not run before it either.
                    tool = registry.tool(request.name)
                    outcome = ToolOutcome(ToolStatus.FAILED, WAITS_FOR_A_PARENT)
                else:
                    tool, outcome = await registry.run(
                        request,
                        conversation_id=self._conversation_id,
                        profile_id=self._profile_id,
                        lang=lang,
                        role=self._role,
                    )
                ran.append((tool, outcome))
                self._calls.append((request, outcome))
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
            if (who := self._who([outcome for _, outcome in ran], lang)) is not None:
                yield who
                return
            restated: list[str] = []  # said last: the question that waits for the answer
            later = read = done = skipped = False
            # A call asked of the parents (M3-08): no model after, which could say it done.
            asked_parent = any(o.summary == APPROVAL_ASKED for _, o in ran)
            # No model after: a call done without its own message is said done, once.
            # (A halt is checked again after the results, and before each restatement.)
            waits = (
                registry.halts != halts
                or asked_parent
                or (self._confirm and any(o.awaiting is not None for _, o in ran))
            )
            for (tool, outcome), request in zip(ran, requests, strict=True):
                if outcome.awaiting is not None:
                    restated.append(self._restated(request, outcome))
                elif outcome.summary in (WAITS_FOR_A_YES, WAITS_FOR_A_PARENT):
                    later = True
                elif outcome.summary == STOPPED:
                    skipped = True  # not run: said once, after the rest
                elif outcome.speech:
                    yield self._say(self._apart(outcome.speech))
                elif tool is None or tool.side_effect == "none":
                    needs_model = read = True
                elif outcome.status is ToolStatus.DONE and waits:
                    if not done:  # no model to say it; once, not about the call that waits
                        yield self._say(self._apart(t("tool.done", lang)))
                    done = True
                elif outcome.status is ToolStatus.DONE:
                    needs_model = True  # done without a fixed message: the model may say so
                else:
                    yield self._say(self._apart(t(f"tool.{outcome.status}", lang)))
            for key in untrue:
                yield self._say(self._apart(t(key, lang)))
            if registry.halts != halts:
                # Everything stopped, before or while this round was said (M3-07): what
                # is left is not done, nothing is restated, the model is not asked again.
                self._awaiting = None
                if skipped or restated or later or needs_model:
                    yield self._say(self._apart(t("tool.stopped_rest", lang)))
                return
            if asked_parent and (later or read):
                # Not done, or data the model would have said: asked again once a parent
                # answered (M3-08).
                yield self._say(self._apart(t("approval.rest_later", lang)))
            elif later or (read and self._awaiting is not None):
                # Not done yet, or data the model would have said: asked again after. A call
                # done without its own message was done: it is not to be asked again.
                yield self._say(self._apart(t("confirm.rest_later", lang)))
            for sentence in restated:
                if registry.halts != halts:  # everything stopped as the rest was said
                    self._awaiting = None
                    yield self._say(self._apart(t("tool.stopped_rest", lang)))
                    return
                yield self._say(self._apart(sentence))
            if not needs_model or self._awaiting is not None or asked_parent:
                # Waiting for the yes, or a parent: the model would say "c'est fait".
                return

    def _set_aside(
        self, requests: list[ToolCallRequest], offered: list[ToolSpec]
    ) -> list[ToolCallRequest]:
        """The calls to run or refuse, without the copied calls to remember.

        In Ben's voice session (M1-07), a birth date said without "retiens" got a call to
        `memory_remember` copied from the history; refused, it went back to the model, which
        answered "C'est entendu, …" with nothing stored. Such a call never reaches the
        model nor the history (where it would be copied again); only the turn log keeps it.
        """
        offered_names = {spec.name for spec in offered}
        kept = []
        for request in requests:
            if request.name == REMEMBER_TOOL and request.name not in offered_names:
                self._calls.append((request, ToolOutcome(ToolStatus.FAILED, NOT_OFFERED)))
                self._left_out += 1
            else:
                kept.append(request)
        return kept

    async def _fast_intent(self, question: str, lang: str) -> ToolCallRequest | None:
        """A call the orchestrator makes itself, without the model.

        A request the grammar of its language covers whole: a timer, the time (M2-04).
        Then memory: forget a known fact, or remember. In Ben's session the model said
        "Noté, ton chat s'appelle…" without the call, and wrote "J'ai oublié que…" itself
        while the fact stayed: it never decides these.
        """
        if self._registry is None:
            return None
        found = fast_match(question, lang, self._assistant_name)
        if found is not None:
            manifest = self._registry.tool(found.tool.replace(".", "_"))
            if manifest is not None and manifest.name == found.tool:
                self._fast = found.tool
                return ToolCallRequest(
                    id=f"call_{uuid.uuid4().hex[:12]}",
                    name=manifest.model_name,
                    arguments=found.arguments,
                )
        if self._memory is None:
            return None
        forget = forget_request(question, lang, self._memory.visible_to(self._profile_id))
        if forget is not None:
            self._fast = "memory.forget"
            return forget
        # "Oui" accepts an offer to note only when it was made to this speaker (M3-04):
        # a follow-up from someone else would store another person's words as theirs.
        accepted = not self._conversation.heard_from_another
        last_answer = self._conversation.last_answer() if accepted else ""
        if not asks_to_remember(question, lang, last_answer):
            return None
        previous = self._conversation.last_exchange() if accepted else ("", "")
        extracted = await fact_to_remember(self._llm, question, lang, previous=previous)
        if extracted is None:
            return None
        self._fast = "memory.remember"
        return remember_request(*extracted)

    def _claim(self, sentence: str, question: str, before: list[str], lang: str) -> str | None:
        """The message to say instead of a model sentence that claims an action not done
        in this turn: "Je m'en souviendrai." with nothing stored, "J'ai oublié." with
        nothing deleted, "Je vous rappellerai…" with no timer, or "C'est fait." after "Je
        peux oublier…" (P-06, M1-01b). `before`: what the model said earlier in this
        round. None when nothing is claimed."""
        found = self._claimed(sentence, question, before, lang)
        return None if found is None else found.instead

    def _claimed(
        self, sentence: str, question: str, before: list[str], lang: str
    ) -> _Claimed | None:
        """`_claim`, with the tools of every claim the sentence makes ("La liste est
        effacée." claims a list and a forgotten fact), and whether it is specific: its own
        words, with the action named when the claim asks it. A claim matched only through
        the request's broad phrases ("efface tout") or a "C'est fait." is not: a specific
        claim comes first ("Efface tout ce que tu sais sur mon chat" is about memory), and
        beside other calls that act it is not told: only an action the request itself
        asks for is (M3-06)."""
        context = " ".join((question, *before, sentence))
        last_answer = self._conversation.last_answer()
        # The message, the one beside other calls, and whether it is specific.
        first: tuple[str, str, bool] | None = None
        matches: list[_Match] = []  # every claim the sentence makes
        for claim in _CLAIMS:
            # Without the tool for this person (plugin, `policy`, budget), its message would
            # offer what Jarvis lacks (M1-15).
            missing = not {claim.tool, *claim.true_after} & self._offerable()
            instead = "tool.unavailable" if missing else claim.instead
            unless = claim.not_when or ()
            asked_for = claim.names is not None and mentions(
                question,
                claim.names,
                lang,
                outranked_by=tuple(k for k in (claim.not_when, claim.not_told_when) if k),
            )
            # Each claim by its own tools: "je règle votre réveil" stays false after a
            # listing that makes "je vous réveillerai" true (M2-08).
            tools = {claim.tool, *claim.true_after}
            if not asked_for:
                tools.update(claim.true_unless_named)
            # Done in an earlier round: by its own tools, except a generic phrase, true
            # after a reminder too ("minuteur lancé" after a reminder stays false, M2-07).
            done_by = tools if not claim.always_told else {claim.tool, *claim.true_after}
            done = any(
                request.name in done_by and outcome.status is ToolStatus.DONE
                for request, outcome in self._calls
            )
            if done:
                continue
            followed = claim.asked_before is not None and mentions(
                last_answer, claim.asked_before, lang
            )
            named = followed or (
                claim.names is not None
                and mentions(context, claim.names, lang, outranked_by=unless)
            )
            asked = (
                claim.asked_by is None
                or named
                or mentions(question, claim.asked_by, lang, outranked_by=unless)
            )
            longer = (
                key
                for key, asked_with in claim.outranked_by
                # A list claim never holds a duration: "…vider la liste dans vingt minutes"
                # is a timer's.
                if mentions(question, asked_with, lang) and not _holds_duration(sentence, lang)
            )
            outranked = tuple(k for k in (claim.offers, *longer) if k)
            if asked and mentions(sentence, claim.words, lang, outranked_by=outranked):
                specific = claim.asked_by is None or named
            elif named and any(mentions(sentence, key, lang) for key in claim.after_naming):
                specific = False  # "C'est fait.": any call that acts may be what it says
            else:
                continue
            if claim.generic and specific:
                # "C'est parti pour vider la liste": the list's own claim comes first.
                specific = asked_for or _holds_duration(question, lang)
            # Told beside other calls only when the request asks for it, or `always_told`:
            # "Je note : je vous rappellerai" after "rappelle-moi…" is about the timer.
            requested = (
                followed or claim.names is None or claim.always_told or claim.generic or asked_for
            )
            beside = claim.beside or f"{claim.instead}_beside"
            matches.append(_Match(beside, frozenset(tools), told=specific and requested))
            if first is None or (specific and not first[2]):
                first = (instead, beside, specific)
        if first is None:
            return None
        return _Claimed(first[0], first[1], tuple(matches))

    def _acts(self, requests: list[ToolCallRequest], offered: list[ToolSpec]) -> bool:
        """Whether the round calls, offered, a tool that acts. A false claim is never said;
        with such a call, the call runs and says its own result, whatever the claim was
        about ("C'est fait." before a timer, a removal, or a clear that waits for its yes):
        a claim never drops an action asked for. Without one ("je vous réveillerai" beside
        a listing of the alarms), the truth is said instead (M3-06)."""
        offered_names = {spec.name for spec in offered}
        for request in requests:
            tool = self._registry.tool(request.name) if self._registry is not None else None
            if request.name in offered_names and tool is not None and tool.side_effect != "none":
                return True
        return False

    def _offerable(self) -> set[str]:
        """The tools offered, whoever speaks and whatever the request (model names, M3-04)."""
        if self._registry is None:
            return set()
        return {spec.name for spec in self._registry.specs(self._profile_id)}

    async def _run_direct(self, request: ToolCallRequest, lang: str) -> AsyncIterator[str]:
        """Run a call of the fast path through the registry (`policy` included).

        Says nothing when a tool that only reads gives data its template cannot say
        ("qu'y a-t-il sur la liste des best-sellers ?": no such household list): the call
        is then forgotten, and the model answers the request (M2-05)."""
        assert self._registry is not None
        tool, outcome = await self._registry.run(
            request,
            conversation_id=self._conversation_id,
            profile_id=self._profile_id,
            lang=lang,
            role=self._role,
        )
        speech = outcome.speech
        render = RENDERERS.get(self._fast or "")
        if speech is None and outcome.status is ToolStatus.DONE and render is not None:
            speech = render(outcome.data, request.arguments, lang)
            if speech is None and tool is not None and tool.side_effect == "none":
                # A read whose data it cannot say ("la liste des best-sellers"): the model
                # reads again. Logged, since the turn log will not list it (P-08).
                log.info("fast path left %s to the model: nothing to say", request.name)
                return
        self._calls.append((request, outcome))
        self._trace += [
            ChatMessage(role="assistant", content="", tool_calls=(request,)),
            ChatMessage(
                role="tool",
                content=data_block(self._registry.source(request.name), outcome, with_data=False),
                tool_call_id=request.id,
                name=request.name,
            ),
        ]
        if (who := self._who([outcome], lang)) is not None:
            yield who
            return
        if outcome.awaiting is not None:
            speech = self._restated(request, outcome)
        if speech is None and outcome.status is not ToolStatus.DONE:
            speech = t(f"tool.{outcome.status}", lang)
        if speech:
            yield self._say(self._apart(speech))

    def _restated(self, request: ToolCallRequest, outcome: ToolOutcome) -> str:
        """The call restated, asking for the yes; one call at a time. Without a way to
        answer (no follow-up window), or for a second one, the refusal as it came."""
        if not self._confirm or self._awaiting is not None or outcome.awaiting is None:
            return outcome.speech or ""
        assert self._registry is not None
        self._awaiting = (request, outcome.awaiting)
        return self._registry.restatement(outcome.awaiting, outcome.awaiting.lang)

    def _who(self, outcomes: Iterable[ToolOutcome], lang: str) -> str | None:
        """ "Qui me parle ?" when `policy` denied a call to a speaker not identified, and
        every call of the turn was refused before it ran: the request runs again once
        answered, and must not do twice what may have been done (a timer set beside a
        denied list; a call unverified, or timed out, may have acted)."""
        if not self._ask_who or not any(outcome.denied for outcome in outcomes):
            return None
        if not all(outcome.denied for _, outcome in self._calls):
            return None
        self._asked_who = True
        return self._say(self._apart(t("speaker.who", lang)))

    def _context(self, question: str, lang: str) -> str:
        """The remembered facts most related to the question, then the date and time, as
        data, then, for a child, the rule for their age from the locales (M3-09); "" with
        none of them. Only the question goes into the history, and the system prompt
        never changes: the prompt cache holds (M3-04).

        Even empty, the facts block is sent: without it, the model looked for a tool to read
        its memory, then wrote a block of its own, which Jarvis read aloud (P-06).
        """
        blocks = []
        if self._memory is not None:
            visible = self._memory.visible_to(self._profile_id)  # never another's (M3-04)
            blocks.append(facts_block(recall(visible, question, lang)))
        if self._now is not None:
            blocks.append(clock_block(self._now()))
        if self._child():  # Jarvis's own rule, not data (M3-09)
            blocks.append(rule_block(t("child.rule", lang)))
        return "\n\n".join(blocks)

    def _child(self) -> bool:
        """Whether the speaker is a child, at this turn: `policy`'s role (the profile's,
        read live, else the role given), or the role their voice gave. Either suffices,
        the safe side: roles unreadable read as a guest's, and close voices give the least
        privileged role of the set (M3-04)."""
        if self._role == "child":
            return True
        if self._registry is None:
            return False
        return self._registry.speaker_role(self._profile_id, self._role) == "child"

    def _apart(self, message: str) -> str:
        """A fixed message as a sentence of its own, even after unfinished model text."""
        before = "".join(self._said)
        newline = "\n" if before and not before[-1].isspace() else ""
        return f"{newline}{message}\n"

    def _say(self, text: str) -> str:
        self._said.append(text)
        return text
