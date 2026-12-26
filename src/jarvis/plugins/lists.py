"""Shared lists (ticket M2-05): groceries, chores, filled by voice by everyone.

The lists belong to the household and live in this plugin's own file, `lists.sqlite3`
in its folder (ADR 0018). A list is created when its first item is added; no tool
deletes a whole list but `list.clear`, behind a confirmation (M3-06). Each item keeps
who added it, for the right to one's data.

Adding and removing confirm themselves from the locales, and only once done (AGENTS
rules 6 and 8). Reading goes back to the model as data, or to the fast path's template.

Names are compared loosely: "la liste de courses", "les courses" and "course" are one
list, "du lait" and "lait" one item. A removal matches approximately ("le lait" finds
"lait demi-écrémé"); with two candidates it asks which, and removes nothing.
"""

from __future__ import annotations

import difflib
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from jarvis.services.tool_hub.plugin import Handler, PluginServices, ToolContext, ToolOutcome
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import spoken_list, t

MAX_ITEMS = 100  # per list: what a family says aloud, with room to spare
MAX_LISTS = 20
FUZZY = 0.8  # how close a misheard item must be ("yahourt" for "yaourts")

_QUOTES = (chr(0x2019), chr(0x2018), chr(0x2BC))  # typographic apostrophes
_APOSTROPHES = str.maketrans(dict.fromkeys(_QUOTES, "'"))
_LIGATURES = str.maketrans({"œ": "oe", "æ": "ae"})
# A word; an apostrophe ends it ("d'amande" is "d'", "amande"); a hyphen separates.
_WORD = re.compile(r"[^\W_]+['" + "".join(_QUOTES) + "]?")


class _Item(BaseModel):
    list: str = Field(min_length=1, max_length=80)  # as said: "la liste des …"
    item: str = Field(min_length=1, max_length=80)


class _List(BaseModel):
    list: str = Field(min_length=1, max_length=80)


class _Person(BaseModel):
    profile_id: str = Field(min_length=1, max_length=64)


@dataclass(frozen=True)
class Entry:
    id: int
    list_id: int
    text: str
    key: str
    added_by: str | None
    added_at: str


@dataclass(frozen=True)
class Named:
    """A list's name as first said ("courses"), and the key it is found by."""

    id: int
    name: str
    key: str


def create(services: PluginServices) -> Mapping[str, Handler]:
    store = ListStore(services.data_dir / "lists.sqlite3" if services.data_dir else ":memory:")

    async def close() -> None:
        store.close()

    services.on_stop.append(close)

    async def list_add(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        return add(_Item.model_validate(arguments), context, share=True)

    def add(args: _Item, context: ToolContext, *, share: bool) -> ToolOutcome:
        lang = context.lang
        name, text = list_name(args.list, lang), item_text(args.item, lang)
        if not text:  # "le", a determiner alone
            return ToolOutcome(ToolStatus.FAILED, "no item")
        named = store.find(list_key(name)) if name else _only(store.lists())
        if named is None and not name:  # "ajoute du lait à la liste", lists or none
            return _failed("no list named", t("list.which_list", lang))
        if named is None:
            if len(store.lists()) >= MAX_LISTS:
                return _failed("too many lists", t("list.too_many", lang))
            named = store.create(name, list_key(name))
        entries = store.entries(named.id)
        same = [entry for entry in entries if entry.key == key(text)]
        # Asked for by another recognised member: the household's, so that erasing one of
        # them does not take it from the other (M3-06). Erased meanwhile (its list may have
        # gone with it): added anew, as if asked again, once.
        author = same[0].added_by if same else None
        shared_by = context.profile_id if author not in (None, context.profile_id) else None
        if share and same and shared_by is not None and not store.share(same[0].id):
            return add(args, context, share=False)
        if same:
            said = t("list.already", lang, list=named.name, item=same[0].text)
            return ToolOutcome(ToolStatus.DONE, "already on the list", speech=said)
        if len(entries) >= MAX_ITEMS:
            return _failed("list full", t("list.full", lang, list=named.name))
        store.add(named.id, text, key(text), context.profile_id, services.clock())
        said = t("list.added", lang, list=named.name, item=text)
        return ToolOutcome(ToolStatus.DONE, "item added", speech=said)

    async def list_read(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _List.model_validate(arguments)
        name = list_name(args.list, context.lang)
        # "la liste" alone: the only one there is; else the model gets the lists' names.
        named = store.find(list_key(name)) if name else _only(store.lists())
        items = [] if named is None else [entry.text for entry in store.entries(named.id)]
        data = {
            "list": name if named is None else named.name,
            "exists": named is not None,
            "items": items,
            "lists": [other.name for other in store.lists()],
        }
        # The summary is what the model reads first: "est vide" was said of the best-sellers.
        if named is not None:
            summary = f"{len(items)} items"
        elif name:
            summary = "the household has no list of that name"
        else:
            summary = "which list? the household's lists are in the data"
        return ToolOutcome(ToolStatus.DONE, summary, data)

    async def list_remove(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Item.model_validate(arguments)
        lang = context.lang
        name, text = list_name(args.list, lang), item_text(args.item, lang)
        if not text:
            return ToolOutcome(ToolStatus.FAILED, "no item")
        named = store.find(list_key(name)) if name else None  # unnamed: every list is searched
        tier, found = matches(store.entries(named.id), text, lang) if named else (UNSURE, [])
        if not found or tier == UNSURE:
            # "Enlève le vélo" said of the wrong list, or of none: the list that has it,
            # by the surest match. A near spelling is never taken from another list.
            best = _surest(store, text, lang)
            if len(best) > 1:
                choices = spoken_list([other.name for other, _ in best], lang, "or")
                said = t("list.which_list_remove", lang, item=text, choices=choices)
                return _failed("on several lists: nothing removed", said)
            if best:
                (named, found), tier = best[0], SURE
            elif not found:  # "le vélo" for "réparer le vélo", on this list or another: asked
                guessed = _guessed(store, text, lang)
                if len(guessed) == 1 and (named is None or guessed[0][0].id == named.id):
                    (named, found), tier = guessed[0], UNSURE
                elif guessed:  # on another list, or several: asked about, none removed
                    texts = {
                        entry.key: entry.text for _, hits in reversed(guessed) for entry in hits
                    }
                    choices = spoken_list(list(reversed(texts.values())), lang, "or")
                    said = t("list.did_you_mean_anywhere", lang, item=text, choices=choices)
                    return _failed("unsure: nothing removed", said)
        if named is None:
            return _failed("not found", t("list.not_found_anywhere", lang, item=text))
        if not found:
            return _failed("not found", t("list.not_found", lang, list=named.name, item=text))
        if tier == UNSURE:  # "poires" for "poivre", "lait de coco" for "lait": asked
            choices = spoken_list([entry.text for entry in found], lang, "or")
            said = t("list.did_you_mean", lang, list=named.name, item=text, choices=choices)
            return _failed("unsure: nothing removed", said)
        if len(found) > 1:
            choices = spoken_list([entry.text for entry in found], lang)
            said = t("list.which", lang, list=named.name, choices=choices)
            return _failed("ambiguous: nothing removed", said)
        store.remove(found[0].id)  # a list left empty goes: `list.add` makes it again
        said = t("list.removed", lang, list=named.name, item=found[0].text)
        return ToolOutcome(ToolStatus.DONE, "item removed", speech=said)

    def to_clear(arguments: dict[str, Any], lang: str) -> Named | ToolOutcome:
        """The list a clearing is about, or why there is none to clear."""
        name = list_name(_List.model_validate(arguments).list, lang)
        lists = store.lists()
        named = store.find(list_key(name)) if name else _only(lists)
        if named is not None:
            return named
        if name:
            return _failed("no such list", t("list.no_such_list", lang, list=name))
        if not lists:
            return _failed("no list at all", t("list.no_list", lang))
        return _failed("which list?", t("list.which_list_clear", lang))

    async def list_find(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """What `list.clear` would empty, for its restatement (M3-06): the list's own
        name, not the model's words. It changes nothing."""
        found = to_clear(arguments, context.lang)
        if isinstance(found, ToolOutcome):
            return found
        return ToolOutcome(ToolStatus.DONE, "list found", {"list": found.name})

    async def list_clear(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """Empty a whole list, which then goes (M3-06). Irreversible: `policy` asks for a
        confirmation first, restated from `list.find`."""
        found = to_clear(arguments, context.lang)
        if isinstance(found, ToolOutcome):
            return found
        store.clear(found.id)
        said = t("list.cleared", context.lang, list=found.name)
        return ToolOutcome(ToolStatus.DONE, "list cleared", speech=said)

    async def list_export(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """The person's data (spec, section 6): the items they added, and those without a
        known author (added before anyone was recognised): the household's, which every
        member's export shows (M3-06)."""
        args = _Person.model_validate(arguments)
        names = {named.id: named.name for named in store.lists()}
        items = [
            {
                "list": names[entry.list_id],
                "item": entry.text,
                "added_by": entry.added_by,
                "added_at": entry.added_at,
            }
            for entry in store.added_by(args.profile_id)
        ]
        return ToolOutcome(ToolStatus.DONE, f"{len(items)} items", {"items": items})

    async def list_erase(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        """Erasure (spec, section 6): irreversible, so `policy` asks for a confirmation
        first. The items the person added; those without an author stay the household's
        (M3-06). A list left empty goes too."""
        args = _Person.model_validate(arguments)
        erased = store.erase(args.profile_id)
        return ToolOutcome(ToolStatus.DONE, f"{erased} items erased", {"erased": erased})

    return {
        "list.add": list_add,
        "list.read": list_read,
        "list.remove": list_remove,
        "list.find": list_find,
        "list.clear": list_clear,
        "list.export": list_export,
        "list.erase": list_erase,
    }


def _failed(summary: str, speech: str) -> ToolOutcome:
    return ToolOutcome(ToolStatus.FAILED, summary, speech=speech)


def _surest(store: ListStore, text: str, lang: str) -> list[tuple[Named, list[Entry]]]:
    """The lists holding `text` by the surest match any list gives; never a guess."""
    found = [(named, *matches(store.entries(named.id), text, lang)) for named in store.lists()]
    sure = [(named, tier, hits) for named, tier, hits in found if hits and tier < UNSURE]
    if not sure:
        return []
    best = min(tier for _, tier, _ in sure)
    return [(named, hits) for named, tier, hits in sure if tier == best]


def _guessed(store: ListStore, text: str, lang: str) -> list[tuple[Named, list[Entry]]]:
    """The lists where `text` is only a guess, to ask about."""
    found = [(named, *matches(store.entries(named.id), text, lang)) for named in store.lists()]
    return [(named, hits) for named, _, hits in found if hits]


def _only(lists: Sequence[Named]) -> Named | None:
    return lists[0] if len(lists) == 1 else None


# --- Names and items --------------------------------------------------------------------


def _words(text: str) -> list[tuple[str, int, int]]:
    """The words of `text`, compared casefolded, with where each starts and ends."""
    return [
        (found.group().casefold().translate(_APOSTROPHES), found.start(), found.end())
        for found in _WORD.finditer(text)
    ]


def _phrases(message: str, lang: str) -> list[tuple[str, ...]]:
    phrases = (tuple(word for word, *_ in _words(p)) for p in t(message, lang).split("|"))
    return sorted((p for p in phrases if p), key=len, reverse=True)


def _strip(text: str, lang: str, *, prefixes: str, suffixes: str | None = None) -> str:
    """`text` without the longest of the `prefixes` phrases at its start, and of the
    `suffixes` at its end; the rest as said. "" when nothing is left ("la liste")."""
    said = _words(text)
    start, end = 0, len(said)
    for phrase in _phrases(prefixes, lang):
        if tuple(word for word, *_ in said[: len(phrase)]) == phrase:
            start = len(phrase)
            break
    for phrase in _phrases(suffixes, lang) if suffixes else ():
        if end - len(phrase) > start and tuple(w for w, *_ in said[-len(phrase) :]) == phrase:
            end -= len(phrase)
            break
    if start >= end:
        return ""
    return text[said[start][1] : said[end - 1][2]].strip()


def list_name(said: str, lang: str) -> str:
    """ "la liste de courses" is "courses"; "the shopping list" is "shopping". The same
    once more ("la liste de la pharmacie" is "pharmacie"), so a name read back from the
    lists is that list again."""
    said = unicodedata.normalize("NFC", said)
    once = _strip(said, lang, prefixes="list.name_prefixes", suffixes="list.name_suffixes")
    name = _strip(once, lang, prefixes="list.name_prefixes", suffixes="list.name_suffixes")
    return aliases(lang).get(list_key(name), name)


def aliases(lang: str) -> dict[str, str]:
    """Each way of saying a list, by its key, to the list it is: "commissions" is
    "courses", whoever names it, the fast path or the model (fourth review of M2-05)."""
    found: dict[str, str] = {}
    for entry in t("list.aliases", lang).split(";"):
        name, _, others = entry.partition("=")
        for other in [name, *others.split("|")]:
            if other.strip():
                found[list_key(other.strip())] = name.strip()
    return found


def item_text(said: str, lang: str) -> str:
    """ "du lait" is "lait": the item as said, without its determiner."""
    return _strip(unicodedata.normalize("NFC", said), lang, prefixes="list.determiners")


def key(text: str) -> str:
    """How items are compared: case, ligatures and plurals aside ("Œufs" is "oeuf"). Not
    accents: "pâté" is not "pâtes" (review of M2-05)."""
    words = (word for word, *_ in _words(unicodedata.normalize("NFC", text).translate(_LIGATURES)))
    return " ".join(word[:-1] if len(word) > 3 and word[-1] in "sx" else word for word in words)


def list_key(name: str) -> str:
    """How list names are compared: as items, and without accents ("taches" is "tâches"),
    since a list is named by voice and by hand alike."""
    return key(
        "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    )


# How sure a match is: the same item; an item holding all the words asked, its main word
# among them ("le lait" for "lait demi-écrémé", not for "chocolat au lait"); or only a
# guess (a near spelling, other words), which is asked about, never acted on (review of
# M2-05: "poires" removed "poivre").
SAME, SURE, UNSURE = 0, 1, 2


def matches(entries: Iterable[Entry], text: str, lang: str) -> tuple[int, list[Entry]]:
    """How sure, and the items `text` may name at that level."""
    entries = list(entries)
    wanted = key(text)
    same = [entry for entry in entries if entry.key == wanted]
    if same:
        return SAME, same
    asked = set(wanted.split())
    holding = [entry for entry in entries if asked <= set(entry.key.split())]
    about = [entry for entry in holding if _main_word(entry.key, lang) in asked]
    if any(not _qualified(entry.key, asked, lang) for entry in about):
        # "lait demi-écrémé" is sure; with "lait d'amande" beside it, both are asked about.
        return SURE, about
    guesses = [
        entry
        for entry in entries
        if entry in holding
        or set(entry.key.split()) <= asked
        or difflib.SequenceMatcher(None, entry.key, wanted).ratio() >= FUZZY
    ]
    return UNSURE, guesses


def _main_word(item_key: str, lang: str) -> str:
    """The word an item is about: the first in French ("lait demi-écrémé"), the last in
    English ("whole milk"), as `list.main_word` says; a quantity before it aside ("6 œufs",
    "2 litres de lait", "paquet de pâtes")."""
    words = item_key.split()
    if t("list.main_word", lang) == "last":
        return words[-1]
    quantities = _key_words("list.quantities", lang)
    rest = [w for w in words if not (w[0].isdigit() or w in quantities)] or words
    return rest[0] if words[0][0].isdigit() or words[0] in quantities else words[0]


def _qualified(item_key: str, asked: set[str], lang: str) -> bool:
    """A complement after the main word the request did not say: "lait de coco",
    "pommes de terre", "pâte à tarte" are other things than "lait", "pommes", "pâtes"
    (French; English puts it first, "almond milk", which this does not catch)."""
    words = item_key.split()
    main = words.index(_main_word(item_key, lang))
    links = _key_words("list.complements", lang)
    after = words[main + 1 :]
    return any(w in links for w in after) and not asked & {w for w in after if w not in links}


def _key_words(message: str, lang: str) -> frozenset[str]:
    return frozenset(key(word) for word in t(message, lang).split("|") if word.strip())


# --- Storage ----------------------------------------------------------------------------


class ListStore:
    """The household's lists, in the plugin's SQLite file (ADR 0018).

    A damaged file is left as it is, unlike the timers' one: the plugin fails to start,
    and the family's lists are not thrown away.
    """

    def __init__(self, path: Path | str) -> None:
        self._db = sqlite3.connect(str(path))
        self._db.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS list (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                key TEXT NOT NULL UNIQUE,
                scope TEXT NOT NULL DEFAULT 'household'
            );
            CREATE TABLE IF NOT EXISTS list_item (
                id INTEGER PRIMARY KEY,
                list_id INTEGER NOT NULL REFERENCES list(id) ON DELETE CASCADE,
                text TEXT NOT NULL,
                key TEXT NOT NULL,
                added_by TEXT,
                added_at TEXT NOT NULL
            );
            """
        )

    def lists(self) -> list[Named]:
        rows = self._db.execute("SELECT id, name, key FROM list ORDER BY id")
        return [Named(*row) for row in rows]

    def find(self, wanted: str) -> Named | None:
        row = self._db.execute("SELECT id, name, key FROM list WHERE key = ?", (wanted,))
        found = row.fetchone()
        return None if found is None else Named(*found)

    def create(self, name: str, wanted: str) -> Named:
        with self._db:
            cursor = self._db.execute("INSERT INTO list (name, key) VALUES (?, ?)", (name, wanted))
        return Named(int(cursor.lastrowid or 0), name, wanted)

    def entries(self, list_id: int) -> list[Entry]:
        rows = self._db.execute(
            "SELECT id, list_id, text, key, added_by, added_at FROM list_item"
            " WHERE list_id = ? ORDER BY id",
            (list_id,),
        )
        return [Entry(*row) for row in rows]

    def add(
        self, list_id: int, text: str, wanted: str, added_by: str | None, now: datetime
    ) -> None:
        added_at = now.astimezone(UTC).isoformat(timespec="seconds")
        with self._db:
            self._db.execute(
                "INSERT INTO list_item (list_id, text, key, added_by, added_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (list_id, text, wanted, added_by, added_at),
            )

    def remove(self, item_id: int) -> None:
        """The item; its list too when it was the last one."""
        with self._db:
            self._db.execute("DELETE FROM list_item WHERE id = ?", (item_id,))
            self._db.execute(
                "DELETE FROM list WHERE id NOT IN (SELECT DISTINCT list_id FROM list_item)"
            )

    def clear(self, list_id: int) -> None:
        """Every item of the list, and the list."""
        with self._db:
            self._db.execute("DELETE FROM list_item WHERE list_id = ?", (list_id,))
            self._db.execute("DELETE FROM list WHERE id = ?", (list_id,))

    def added_by(self, profile_id: str) -> list[Entry]:
        rows = self._db.execute(
            "SELECT id, list_id, text, key, added_by, added_at FROM list_item"
            " WHERE added_by = ? OR added_by IS NULL ORDER BY id",
            (profile_id,),
        )
        return [Entry(*row) for row in rows]

    def share(self, item_id: int) -> bool:
        """Make an item the household's (no author); False if it is gone (erased)."""
        with self._db:
            cursor = self._db.execute(
                "UPDATE list_item SET added_by = NULL WHERE id = ?", (item_id,)
            )
        return cursor.rowcount > 0

    def erase(self, profile_id: str) -> int:
        with self._db:
            erased = self._db.execute(
                "DELETE FROM list_item WHERE added_by = ?", (profile_id,)
            ).rowcount
            self._db.execute(
                "DELETE FROM list WHERE id NOT IN (SELECT DISTINCT list_id FROM list_item)"
            )
        return erased

    def close(self) -> None:
        self._db.close()


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (ADR 0018)
    from jarvis.services.tool_hub.serve import main

    main("lists", create)
