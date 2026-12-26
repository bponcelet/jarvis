"""Shared lists (ticket M2-05): add, read and remove, filled by everyone."""

from __future__ import annotations

import sqlite3
import unicodedata
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from jarvis.plugins.lists import MAX_ITEMS, MAX_LISTS, ListStore, create
from jarvis.services.tool_hub.plugin import Handler, PluginServices, ToolContext
from jarvis.shared.config import JarvisConfig, LLMSettings
from jarvis.shared.events import ToolStatus

CONFIG = JarvisConfig(llm=LLMSettings(model="m"))


def context(profile_id: str | None = None, lang: str = "fr") -> ToolContext:
    return ToolContext(call_id="call_1", conversation_id="c", profile_id=profile_id, lang=lang)


class Lists:
    """The plugin's handlers, called as the registry would."""

    def __init__(self, services: PluginServices) -> None:
        self.services = services
        self.tools: Mapping[str, Handler] = create(services)

    async def add(self, item: str, name: str = "courses", **kw: Any) -> Any:
        return await self.tools["list.add"]({"list": name, "item": item}, context(**kw))

    async def read(self, name: str = "courses", **kw: Any) -> Any:
        return await self.tools["list.read"]({"list": name}, context(**kw))

    async def remove(self, item: str, name: str = "courses", **kw: Any) -> Any:
        return await self.tools["list.remove"]({"list": name, "item": item}, context(**kw))

    async def clear(self, name: str = "courses", **kw: Any) -> Any:
        return await self.tools["list.clear"]({"list": name}, context(**kw))

    async def find(self, name: str = "courses", **kw: Any) -> Any:
        return await self.tools["list.find"]({"list": name}, context(**kw))

    async def items(self, name: str = "courses") -> list[str]:
        return list((await self.read(name)).data["items"])

    async def close(self) -> None:
        for stop in self.services.on_stop:
            await stop()


@pytest.fixture
async def lists() -> AsyncIterator[Lists]:
    plugin = Lists(PluginServices(config=CONFIG))
    yield plugin
    await plugin.close()


async def test_an_item_is_added_and_confirmed_from_the_locales(lists: Lists) -> None:
    outcome = await lists.add("du lait")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Ajouté à la liste courses : lait."
    assert await lists.items() == ["lait"]


async def test_reading_returns_data_for_the_model(lists: Lists) -> None:
    await lists.add("lait")
    await lists.add("des œufs")
    outcome = await lists.read()
    assert outcome.status is ToolStatus.DONE and outcome.speech is None
    assert outcome.data == {
        "list": "courses",
        "exists": True,
        "items": ["lait", "œufs"],
        "lists": ["courses"],
    }


@pytest.mark.parametrize(
    "name", ["la liste de courses", "liste des courses", "Courses", "les courses", "course"]
)
async def test_a_list_has_one_name_however_it_is_said(lists: Lists, name: str) -> None:
    await lists.add("lait")
    await lists.add("pain", name)
    assert await lists.items() == ["lait", "pain"]
    assert (await lists.read()).data["lists"] == ["courses"]


async def test_lists_are_created_on_first_use_and_kept_apart(lists: Lists) -> None:
    await lists.add("lait")
    await lists.add("réparer le vélo", "tâches")
    assert await lists.items() == ["lait"]
    assert await lists.items("tâches") == ["réparer le vélo"]
    assert (await lists.read("tâches")).data["lists"] == ["courses", "tâches"]


async def test_an_unknown_list_is_read_as_missing(lists: Lists) -> None:
    await lists.add("lait")
    outcome = await lists.read("bricolage")
    assert outcome.status is ToolStatus.DONE
    assert outcome.data == {"list": "bricolage", "exists": False, "items": [], "lists": ["courses"]}
    assert outcome.summary == "the household has no list of that name"  # read by the model


@pytest.mark.parametrize("again", ["lait", "du lait", "Lait", "le lait"])
async def test_the_same_item_twice_is_kept_once(lists: Lists, again: str) -> None:
    await lists.add("lait")
    outcome = await lists.add(again)
    assert outcome.status is ToolStatus.DONE  # it is on the list: what was asked holds
    assert outcome.speech == "Il y a déjà lait sur la liste courses."
    assert await lists.items() == ["lait"]


async def test_a_plural_is_the_same_item(lists: Lists) -> None:
    await lists.add("œuf")
    await lists.add("des oeufs")
    assert await lists.items() == ["œuf"]


async def test_removing_an_item(lists: Lists) -> None:
    await lists.add("lait")
    await lists.add("pain")
    outcome = await lists.remove("le lait")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Retiré de la liste courses : lait."
    assert await lists.items() == ["pain"]


async def test_removal_matches_approximately(lists: Lists) -> None:
    await lists.add("lait demi-écrémé")
    await lists.add("pain")
    outcome = await lists.remove("le lait")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Retiré de la liste courses : lait demi-écrémé."
    assert await lists.items() == ["pain"]


async def test_a_misheard_word_is_asked_about_not_removed(lists: Lists) -> None:
    await lists.add("yaourts")
    outcome = await lists.remove("yahourt")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == (
        "Je ne trouve pas yahourt sur la liste courses. Vouliez-vous dire yaourts ?"
    )
    assert await lists.items() == ["yaourts"]


@pytest.mark.parametrize(
    ("on_list", "asked"),
    [("poivre", "les poires"), ("gommes", "les pommes"), ("lait", "le lait de coco")],
)
async def test_a_guess_is_never_removed(lists: Lists, on_list: str, asked: str) -> None:
    """Review of M2-05: "poires" removed "poivre", "lait de coco" removed "lait"."""
    await lists.add(on_list)
    outcome = await lists.remove(asked)
    assert outcome.status is ToolStatus.FAILED and "Vouliez-vous dire" in (outcome.speech or "")
    assert await lists.items() == [on_list]


async def test_a_guess_is_never_taken_from_another_list(lists: Lists) -> None:
    await lists.add("poivre")
    await lists.add("vélo", "tâches")
    outcome = await lists.remove("les poires", "tâches")
    assert outcome.status is ToolStatus.FAILED  # asked about, where it is
    assert outcome.speech == "Je ne trouve pas poires tel quel. Vouliez-vous dire poivre ?"
    assert await lists.items() == ["poivre"]


async def test_the_surest_match_wins_across_lists(lists: Lists) -> None:
    await lists.add("piles")
    await lists.add("acheter des piles", "tâches")
    outcome = await lists.remove("les piles", "la liste")
    assert outcome.speech == "Retiré de la liste courses : piles."
    assert await lists.items("tâches") == ["acheter des piles"]


async def test_an_item_on_two_lists_asks_which_list(lists: Lists) -> None:
    await lists.add("piles")
    await lists.add("piles", "bricolage")
    outcome = await lists.remove("les piles", "la liste")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == (
        "Je trouve piles sur plusieurs listes : courses ou bricolage. "
        "Sur laquelle dois-je le retirer ?"
    )
    assert await lists.items() == ["piles"] and await lists.items("bricolage") == ["piles"]


async def test_a_list_emptied_by_removals_goes(lists: Lists) -> None:
    """A stray list ("courses aussi") must not stay forever: no tool deletes a list."""
    await lists.add("lait", "courses aussi")
    await lists.add("pain")
    await lists.remove("lait", "courses aussi")
    assert (await lists.read()).data["lists"] == ["courses"]


async def test_names_are_compared_without_accents(lists: Lists) -> None:
    await lists.add("vélo", "tâches")
    await lists.add("pneu", "taches")
    assert await lists.items("Tâches") == ["vélo", "pneu"]


async def test_an_exact_match_wins_over_longer_items(lists: Lists) -> None:
    await lists.add("lait")
    await lists.add("lait d'amande")
    await lists.remove("lait")
    assert await lists.items() == ["lait d'amande"]


async def test_an_ambiguous_removal_asks_instead_of_guessing(lists: Lists) -> None:
    await lists.add("lait demi-écrémé")
    await lists.add("lait d'amande")
    outcome = await lists.remove("le lait")
    assert outcome.status is ToolStatus.FAILED  # nothing removed
    assert outcome.speech == (
        "Sur la liste courses, il y a lait demi-écrémé et lait d'amande. Lequel dois-je retirer ?"
    )
    assert await lists.items() == ["lait demi-écrémé", "lait d'amande"]


async def test_removing_what_is_not_there_fails(lists: Lists) -> None:
    await lists.add("lait")
    outcome = await lists.remove("chocolat")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je ne trouve pas chocolat sur la liste courses."
    assert await lists.items() == ["lait"]


async def test_removal_looks_in_the_other_lists_when_the_named_one_lacks_it(
    lists: Lists,
) -> None:
    await lists.add("lait")
    await lists.add("vélo", "tâches")
    outcome = await lists.remove("vélo", "courses")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "Retiré de la liste tâches : vélo."
    assert await lists.items("tâches") == []


async def test_removal_from_no_list_at_all(lists: Lists) -> None:
    outcome = await lists.remove("lait", "bricolage")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je ne trouve lait sur aucune liste."


async def test_who_added_an_item_is_kept_and_exported(lists: Lists) -> None:
    await lists.add("lait", profile_id="p_parent")
    await lists.add("pain", profile_id="p_teen")
    outcome = await lists.tools["list.export"]({"profile_id": "p_parent"}, context())
    assert outcome.status is ToolStatus.DONE
    (exported,) = outcome.data["items"]
    assert exported["list"] == "courses" and exported["item"] == "lait"
    assert exported["added_by"] == "p_parent" and exported["added_at"].endswith("+00:00")


async def test_erasure_removes_the_persons_items_only(lists: Lists) -> None:
    await lists.add("lait", profile_id="p_parent")
    await lists.add("pain", profile_id="p_teen")
    await lists.add("vélo", "tâches", profile_id="p_parent")
    outcome = await lists.tools["list.erase"]({"profile_id": "p_parent"}, context())
    assert outcome.status is ToolStatus.DONE
    assert await lists.items() == ["pain"]
    assert (await lists.read()).data["lists"] == ["courses"]  # an emptied list goes too


async def test_items_without_author_are_exported_but_stay_the_household_s(
    lists: Lists,
) -> None:
    """M3-06: an item added before anyone was recognised has no author. Everyone's export
    shows it; one person's erasure leaves it to the household (spec, section 6)."""
    await lists.add("lait")
    await lists.add("pain", profile_id="p_parent")
    exported = await lists.tools["list.export"]({"profile_id": "p_parent"}, context())
    assert [entry["item"] for entry in exported.data["items"]] == ["lait", "pain"]
    erased = await lists.tools["list.erase"]({"profile_id": "p_parent"}, context())
    assert erased.status is ToolStatus.DONE and erased.data == {"erased": 1}
    assert await lists.items() == ["lait"]


async def test_an_item_two_members_asked_for_is_the_household_s(lists: Lists) -> None:
    # Fourth review of PR 87: the second member hears "already on the list" and nothing
    # is stored for them; erasing the first would take their item too.
    await lists.add("lait", profile_id="p_parent")
    await lists.add("lait", profile_id="p_parent")  # the same member: still theirs
    await lists.add("lait")  # an unrecognised voice: still theirs
    exported = await lists.tools["list.export"]({"profile_id": "p_parent"}, context())
    assert [entry["added_by"] for entry in exported.data["items"]] == ["p_parent"]
    await lists.add("du lait", profile_id="p_teen")
    erased = await lists.tools["list.erase"]({"profile_id": "p_parent"}, context())
    assert erased.data == {"erased": 0} and await lists.items() == ["lait"]


async def test_an_item_erased_while_it_is_shared_is_added_anew(
    lists: Lists, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fifth review of PR 87: erased between the read and the sharing, it was "already
    # on the list" though gone.
    await lists.add("lait", profile_id="p_parent")
    share = ListStore.share

    def erased_first(store: ListStore, item_id: int) -> bool:
        store.erase("p_parent")
        return share(store, item_id)

    monkeypatch.setattr(ListStore, "share", erased_first)
    outcome = await lists.add("lait", profile_id="p_teen")
    assert outcome.summary == "item added" and await lists.items() == ["lait"]
    exported = await lists.tools["list.export"]({"profile_id": "p_teen"}, context())
    assert [entry["added_by"] for entry in exported.data["items"]] == ["p_teen"]


@pytest.mark.parametrize(
    "arguments",
    [{"list": "courses"}, {"list": "courses", "item": ""}, {"list": "", "item": "lait"},
     {"list": "courses", "item": "x" * 81}, {"list": "x" * 81, "item": "lait"}],
)  # fmt: skip
async def test_bad_arguments_are_refused(lists: Lists, arguments: dict[str, Any]) -> None:
    with pytest.raises((ValidationError, ValueError)):
        await lists.tools["list.add"](arguments, context())
    assert (await lists.read()).data["lists"] == []


async def test_a_determiner_alone_is_no_item(lists: Lists) -> None:
    assert (await lists.add("le")).status is ToolStatus.FAILED
    assert (await lists.remove("le")).status is ToolStatus.FAILED
    assert (await lists.read()).data["lists"] == []


@pytest.mark.parametrize("unnamed", ["la liste", "liste", "la liste de"])
async def test_an_unnamed_list_is_the_only_one_there_is(lists: Lists, unnamed: str) -> None:
    await lists.add("lait")
    outcome = await lists.add("pain", unnamed)
    assert outcome.speech == "Ajouté à la liste courses : pain."
    assert (await lists.read(unnamed)).data["items"] == ["lait", "pain"]


async def test_an_unnamed_list_among_several_is_asked(lists: Lists) -> None:
    await lists.add("lait")
    await lists.add("vélo", "tâches")
    outcome = await lists.add("pain", "la liste")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Sur quelle liste dois-je l'ajouter ?"
    read = await lists.read("la liste")
    assert read.data == {"list": "", "exists": False, "items": [], "lists": ["courses", "tâches"]}


async def test_without_any_list_an_unnamed_one_is_asked(lists: Lists) -> None:
    outcome = await lists.add("pain", "la liste")
    assert outcome.speech == "Sur quelle liste dois-je l'ajouter ?"
    assert (await lists.read()).data["lists"] == []


async def test_removing_from_an_unnamed_list_searches_them_all(lists: Lists) -> None:
    """In the suite, "Supprime le vélo de la liste" got `list: "la liste"` (M2-05)."""
    await lists.add("lait")
    await lists.add("réparer le vélo", "tâches")
    outcome = await lists.remove("le vélo", "la liste")
    # "vélo" is not the word the task begins with: asked, never removed (review of M2-05).
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == (
        "Je ne trouve pas vélo sur la liste tâches. Vouliez-vous dire réparer le vélo ?"
    )
    outcome = await lists.remove("réparer le vélo", "la liste")
    assert outcome.speech == "Retiré de la liste tâches : réparer le vélo."


async def test_an_item_is_sure_only_by_its_main_word(lists: Lists) -> None:
    """Review of M2-05: "Enlève le lait" removed "chocolat au lait"."""
    await lists.add("chocolat au lait")
    await lists.add("pain")
    outcome = await lists.remove("lait")
    assert outcome.status is ToolStatus.FAILED and "chocolat au lait" in (outcome.speech or "")
    assert len(await lists.items()) == 2
    await lists.add("lait demi-écrémé")
    outcome = await lists.remove("lait")
    assert outcome.speech == "Retiré de la liste courses : lait demi-écrémé."


async def test_english_items_are_about_their_last_word(lists: Lists) -> None:
    await lists.add("milk chocolate", "shopping", lang="en")
    await lists.add("whole milk", "shopping", lang="en")
    outcome = await lists.remove("milk", "shopping", lang="en")
    assert outcome.speech == "Removed from the shopping list: whole milk."


async def test_accents_tell_items_apart(lists: Lists) -> None:
    """Review of M2-05: "pâté" was "already" there as "pâtes", and removed it."""
    await lists.add("pâtes")
    outcome = await lists.add("pâté")
    assert outcome.speech == "Ajouté à la liste courses : pâté."
    assert await lists.items() == ["pâtes", "pâté"]
    await lists.remove("pâté")
    assert await lists.items() == ["pâtes"]


async def test_english_the_list_is_the_only_list(lists: Lists) -> None:
    """Review of M2-05: "the list" made a list named "list"."""
    await lists.add("milk", "shopping", lang="en")
    outcome = await lists.add("bread", "the list", lang="en")
    assert outcome.speech == "Added to the shopping list: bread."
    assert (await lists.read("my list", lang="en")).data["items"] == ["milk", "bread"]


async def test_a_full_list_says_so(lists: Lists) -> None:
    for number in range(MAX_ITEMS):
        await lists.add(f"article {number}")
    outcome = await lists.add("lait")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "La liste courses est pleine : retirez d'abord quelque chose."
    assert len(await lists.items()) == MAX_ITEMS


async def test_the_number_of_lists_is_bounded(lists: Lists) -> None:
    for number in range(MAX_LISTS):
        await lists.add("lait", f"liste {number}")
    outcome = await lists.add("lait", "encore une")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "J'ai déjà trop de listes pour en commencer une autre."


async def test_english(lists: Lists) -> None:
    outcome = await lists.add("some milk", "the shopping list", lang="en")
    assert outcome.speech == "Added to the shopping list: milk."
    assert (await lists.read("shopping", lang="en")).data["items"] == ["milk"]
    removed = await lists.remove("the milk", "shopping", lang="en")
    assert removed.speech == "Removed from the shopping list: milk."


async def test_lists_are_kept_in_the_plugins_folder(tmp_path: Path) -> None:
    first = Lists(PluginServices(config=CONFIG, data_dir=tmp_path))
    await first.add("lait", profile_id="p_parent")
    await first.close()
    assert (tmp_path / "lists.sqlite3").exists()
    second = Lists(PluginServices(config=CONFIG, data_dir=tmp_path))
    try:
        assert await second.items() == ["lait"]
    finally:
        await second.close()


def test_a_damaged_file_stops_the_plugin_and_is_kept(tmp_path: Path) -> None:
    """Unlike the timers' file, the family's lists are never thrown away (review of M2-05)."""
    damaged = b"not a database, " * 64
    (tmp_path / "lists.sqlite3").write_bytes(damaged)
    with pytest.raises(sqlite3.DatabaseError):
        create(PluginServices(config=CONFIG, data_dir=tmp_path))
    assert (tmp_path / "lists.sqlite3").read_bytes() == damaged


@pytest.mark.parametrize(
    ("stored", "asked"),
    [("6 œufs", "les œufs"), ("six œufs", "les œufs"), ("2 litres de lait", "le lait"),
     ("paquet de pâtes", "les pâtes")],
)  # fmt: skip
async def test_a_quantity_is_not_the_main_word(lists: Lists, stored: str, asked: str) -> None:
    """Third review of M2-05: "Enlève les œufs" asked "Vouliez-vous dire 6 œufs ?"."""
    await lists.add(stored)
    outcome = await lists.remove(asked)
    assert outcome.status is ToolStatus.DONE and await lists.items() == []


@pytest.mark.parametrize(
    ("stored", "asked"),
    [("lait de coco", "le lait"), ("pommes de terre", "les pommes"), ("pâte à tarte", "les pâtes")],
)  # fmt: skip
async def test_a_complement_makes_another_thing(lists: Lists, stored: str, asked: str) -> None:
    """Third review of M2-05: "Enlève le lait" removed "lait de coco"."""
    await lists.add(stored)
    outcome = await lists.remove(asked)
    assert outcome.status is ToolStatus.FAILED and stored in (outcome.speech or "")
    assert await lists.items() == [stored]
    outcome = await lists.remove(stored)
    assert outcome.status is ToolStatus.DONE


async def test_a_complement_beside_a_sure_item_is_asked_about(lists: Lists) -> None:
    await lists.add("lait demi-écrémé")
    await lists.add("lait d'amande")
    outcome = await lists.remove("le lait")
    assert outcome.status is ToolStatus.FAILED and len(await lists.items()) == 2


async def test_guesses_on_several_lists_are_all_asked_about(lists: Lists) -> None:
    """Third review of M2-05: "Je ne trouve lait sur aucune liste." was said."""
    await lists.add("chocolat au lait")
    await lists.add("acheter du lait", "tâches")
    outcome = await lists.remove("le lait", "la liste")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == (
        "Je ne trouve pas lait tel quel. Vouliez-vous dire chocolat au lait ou acheter du lait ?"
    )


async def test_decomposed_accents_are_the_same_item(lists: Lists) -> None:
    """Third review of M2-05: "crème" in NFD was a second "crème"."""
    await lists.add("crème")
    outcome = await lists.add(unicodedata.normalize("NFD", "crème"))
    assert outcome.summary == "already on the list"
    assert (await lists.remove(unicodedata.normalize("NFD", "la crème"))).status is ToolStatus.DONE


async def test_a_name_read_back_is_the_same_list(lists: Lists) -> None:
    """Third review of M2-05: "la liste de la pharmacie" was stored as "la pharmacie"."""
    await lists.add("pansements", "la liste de la pharmacie")
    (name,) = (await lists.read("la liste")).data["lists"]
    assert name == "pharmacie"
    assert (await lists.read(name)).data["items"] == ["pansements"]


async def test_a_list_said_another_way_is_one_list(lists: Lists) -> None:
    """Fourth review of M2-05: the model passing "commissions" made a second list."""
    await lists.add("lait", "la liste des commissions")
    await lists.add("pain", "choses à faire")
    assert await lists.items("courses") == ["lait"]
    assert (await lists.read("la liste")).data["lists"] == ["courses", "tâches"]
    await lists.add("milk", "grocery", lang="en")
    assert (await lists.read("shopping", lang="en")).data["items"] == ["milk"]


async def test_a_guess_on_another_list_is_not_said_of_the_named_one(lists: Lists) -> None:
    await lists.add("pain")
    await lists.add("acheter du lait", "tâches")
    outcome = await lists.remove("le lait", "courses")
    assert outcome.speech == ("Je ne trouve pas lait tel quel. Vouliez-vous dire acheter du lait ?")


async def test_the_same_guess_on_two_lists_is_said_once(lists: Lists) -> None:
    await lists.add("lait de coco")
    await lists.add("lait de coco", "tâches")
    outcome = await lists.remove("le lait", "la liste")
    assert outcome.speech == "Je ne trouve pas lait tel quel. Vouliez-vous dire lait de coco ?"


async def test_clearing_a_list_empties_it_and_it_goes(lists: Lists) -> None:
    # M3-06: behind the confirmation; the other lists stay.
    await lists.add("lait")
    await lists.add("pain")
    await lists.add("vélo", "tâches")
    outcome = await lists.clear("la liste de courses")
    assert outcome.status is ToolStatus.DONE
    assert outcome.speech == "J'ai vidé la liste courses."
    assert (await lists.read()).data["lists"] == ["tâches"]
    assert await lists.items("tâches") == ["vélo"]


async def test_clearing_a_list_that_does_not_exist_fails(lists: Lists) -> None:
    await lists.add("lait")
    outcome = await lists.clear("bricolage")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Il n'y a pas de liste bricolage."
    assert await lists.items() == ["lait"]


async def test_clearing_an_unnamed_list_among_several_asks_which(lists: Lists) -> None:
    await lists.add("lait")
    await lists.add("vélo", "tâches")
    outcome = await lists.clear("la liste")
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Quelle liste dois-je vider ?"
    assert (await lists.read()).data["lists"] == ["courses", "tâches"]


async def test_an_unnamed_list_cleared_is_the_only_one_there_is(lists: Lists) -> None:
    await lists.add("lait")
    assert (await lists.clear("la liste")).speech == "J'ai vidé la liste courses."


async def test_finding_the_list_to_clear_gives_its_own_name_and_changes_nothing(
    lists: Lists,
) -> None:
    # What the restatement says (M3-06): the list's name as first said, not the model's.
    await lists.add("lait", "la liste des courses")
    outcome = await lists.find("liste de course")
    assert outcome.status is ToolStatus.DONE and outcome.data["list"] == "courses"
    assert await lists.items() == ["lait"]


async def test_finding_no_list_says_so_as_clearing_would(lists: Lists) -> None:
    await lists.add("lait")
    await lists.add("vélo", "tâches")
    for name, said in (
        ("bricolage", "Il n'y a pas de liste bricolage."),
        ("la liste", "Quelle liste dois-je vider ?"),
    ):
        outcome = await lists.find(name)
        assert outcome.status is ToolStatus.FAILED and outcome.speech == said


async def test_clearing_in_english(lists: Lists) -> None:
    await lists.add("milk", "shopping", lang="en")
    found = await lists.find("the shopping list", lang="en")
    assert found.data["list"] == "shopping"
    outcome = await lists.clear("the shopping list", lang="en")
    assert outcome.speech == "I've emptied the shopping list."


async def test_clearing_without_any_list_says_there_is_none(lists: Lists) -> None:
    for outcome in (await lists.clear("la liste"), await lists.find("la liste")):
        assert outcome.status is ToolStatus.FAILED
        assert outcome.speech == "Il n'y a aucune liste pour le moment."
