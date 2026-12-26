"""Export and erasure across every store (ticket M3-01). Names are generated."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from jarvis.services.household import rights
from jarvis.services.household.store import Household
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn_log import TurnLog, TurnRecord
from jarvis.services.policy.policy import KEYBOARD
from jarvis.services.tool_hub.plugin import ToolOutcome
from jarvis.shared.events import ToolStatus

WHEN = datetime(2026, 12, 11, 10, 0, tzinfo=UTC)


class Plugins:
    """Stands for `ToolRegistry`: the methods the rights use. A plugin's data None: it
    cannot be read nor erased. `no_erase`: plugins without an erase tool."""

    def __init__(
        self, data: dict[str, dict[str, Any] | None], no_erase: frozenset[str] = frozenset()
    ) -> None:
        self.data = data
        self.no_erase = no_erase
        self.calls: list[tuple[str, str]] = []
        self.erased: list[tuple[str, str]] = []
        self.yes_from: set[str] = set()

    def export_tools(self) -> dict[str, str]:
        return {plugin_id: f"{plugin_id}_export" for plugin_id in self.data}

    def erase_tools(self) -> dict[str, str]:
        return {p: f"{p}_erase" for p in self.data if p not in self.no_erase}

    async def erase(
        self, plugin_id: str, profile_id: str, *, lang: str, yes_from: str
    ) -> ToolOutcome:
        """The person's own records go; the household's (no owner) stay."""
        self.erased.append((plugin_id, profile_id))
        self.yes_from.add(yes_from)
        found = self.data[plugin_id]
        if found is None:
            return ToolOutcome(ToolStatus.FAILED, "plugin not running")
        count = 0
        for key, records in found.items():
            kept = [
                r for r in records if profile_id not in (r.get("added_by"), r.get("profile_id"))
            ]
            count += len(records) - len(kept)
            found[key] = kept
        return ToolOutcome(ToolStatus.DONE, f"{count} erased", {"erased": count})

    async def export(self, plugin_id: str, profile_id: str, *, lang: str) -> ToolOutcome:
        self.calls.append((plugin_id, profile_id))
        found = self.data[plugin_id]
        if found is None:
            return ToolOutcome(ToolStatus.FAILED, "plugin not running")
        return ToolOutcome(ToolStatus.DONE, "", found)


def stores(tmp_path: Path, plugins: Plugins | None) -> rights.Stores:
    home, _ = Household.open("sqlite:///:memory:")
    return rights.Stores(
        home,
        TurnLog(tmp_path / "turns.jsonl"),
        TrialLog(tmp_path / "trial-log.md"),
        FactStore(":memory:"),
        plugins,  # type: ignore[arg-type]
        tmp_path / "exports",
    )


def fill(world: rights.Stores, mine: str, other: str) -> None:
    for who, question in ((mine, "Question one"), (other, "Question two"), (None, "Three")):
        turn = world.turn_log.append(
            TurnRecord(
                conversation_id="c_1", ended_at=WHEN, lang="fr", question=question, profile_id=who
            )
        )
        world.trial_log.add(turn)
    world.memory.add("likes tea", "en", scope="person", profile_id=mine)
    world.memory.add("likes coffee", "en", scope="person", profile_id=other)
    world.memory.add("the bins go out on Monday", "en")


async def test_export_holds_the_person_s_data_in_every_store_and_no_one_else_s(
    tmp_path: Path,
) -> None:
    plugins = Plugins({"lists": {"items": [{"item": "milk", "added_by": None}]}})
    world = stores(tmp_path, plugins)
    mine = world.household.add("Alpha", "teen", "fr")
    other = world.household.add("Beta", "adult", "fr")
    fill(world, mine.id, other.id)

    data, report = await rights.export(mine, world, lang="fr")

    assert data["household"]["profile"][0]["id"] == mine.id
    assert [turn["question"] for turn in data["turns"]] == ["Question one"]
    assert len(data["trials"]) == 1 and "Question one" in data["trials"][0]
    assert [fact["text"] for fact in data["memory"]] == ["likes tea"]
    assert data["plugins"] == {"lists": {"items": [{"item": "milk", "added_by": None}]}}
    assert plugins.calls == [("lists", mine.id)]  # the person goes in the argument only
    assert report.complete
    assert {result.store for result in report.results} == {
        "household",
        "turn log",
        "trial log",
        "memory",
        "plugin lists",
    }


async def test_a_plugin_that_fails_is_reported_not_hidden(tmp_path: Path) -> None:
    world = stores(tmp_path, Plugins({"lists": None}))
    mine = world.household.add("Gamma", "adult", "fr")
    data, report = await rights.export(mine, world, lang="fr")
    assert "lists" not in data["plugins"] and not report.complete
    assert ("plugin lists", "failed") in {(r.store, r.status) for r in report.results}


async def test_erase_removes_the_person_everywhere_and_keeps_the_others(
    tmp_path: Path,
) -> None:
    # Household records (no owner) are everyone's: they stay, and leave no tombstone.
    plugins = Plugins({"lists": {"items": [{"item": "milk", "added_by": None}]}})
    world = stores(tmp_path, plugins)
    mine = world.household.add("Delta", "child", "fr")
    other = world.household.add("Epsilon", "parent", "fr")
    fill(world, mine.id, other.id)

    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)

    assert report.complete
    assert world.household.find(mine.id) is None
    assert world.turn_log.of_person(mine.id) == [] and len(world.turn_log) == 2
    assert world.trial_log.of_person(mine.id) == []
    assert len(world.trial_log.of_person(other.id)) == 1
    assert world.memory.of_person(mine.id) == []
    assert {fact.text for fact in world.memory.all()} == {
        "likes coffee",
        "the bins go out on Monday",
    }
    assert world.household.find(other.id) is not None


async def test_erase_deletes_the_person_s_export_files(tmp_path: Path) -> None:
    world = stores(tmp_path, Plugins({}))
    mine = world.household.add("Lambda", "adult", "fr")
    other = world.household.add("Mu", "adult", "fr")
    world.exports.mkdir()
    for name in (f"{mine.id}-20261211T100000Z.json", f"{other.id}-20261211T100000Z.json"):
        (world.exports / name).write_text("{}", encoding="utf-8")
    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)
    assert ("exports", "done", 1) in {(r.store, r.status, r.count) for r in report.results}
    assert [path.name for path in world.exports.iterdir()] == [f"{other.id}-20261211T100000Z.json"]


async def test_a_store_that_cannot_be_written_keeps_the_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = stores(tmp_path, Plugins({}))
    mine = world.household.add("Nu", "adult", "fr")

    def locked(profile_id: str) -> int:
        raise PermissionError("in use")  # Windows: Jarvis has the file open

    monkeypatch.setattr(world.turn_log, "erase_person", locked)
    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)
    assert ("turn log", "failed") in {(r.store, r.status) for r in report.results}
    assert world.memory.of_person(mine.id) == []  # the others went on
    assert world.household.find(mine.id) is not None  # run it again


async def test_each_plugin_erases_the_person_s_own_records_through_its_tool(
    tmp_path: Path,
) -> None:
    # M3-06: through each plugin's hidden erase tool; the household's records stay.
    plugins = Plugins({"time_and_timers": None, "lists": None})
    world = stores(tmp_path, plugins)
    mine = world.household.add("Zeta", "teen", "fr")
    plugins.data["lists"] = {"items": [{"item": "milk", "added_by": mine.id}]}
    plugins.data["time_and_timers"] = {"timers": [{"label": "x", "profile_id": None}]}

    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)

    assert report.complete and world.household.find(mine.id) is None
    results = {(r.store, r.status, r.count) for r in report.results}
    assert {("plugin lists", "done", 1), ("plugin time_and_timers", "done", 0)} <= results
    assert sorted(plugins.erased) == [("lists", mine.id), ("time_and_timers", mine.id)]
    assert plugins.yes_from == {KEYBOARD}  # the command's y/N grants each plugin's erasure
    assert plugins.data["time_and_timers"] == {"timers": [{"label": "x", "profile_id": None}]}


async def test_a_plugin_erasure_that_fails_keeps_a_tombstone_until_run_again(
    tmp_path: Path,
) -> None:
    plugins = Plugins({"lists": None})  # not running
    world = stores(tmp_path, plugins)
    mine = world.household.add("Theta", "teen", "fr")

    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)

    assert not report.complete
    assert ("plugin lists", "failed") in {(r.store, r.status) for r in report.results}
    stone = world.household.find(mine.id)
    assert stone is not None and stone.name is None and stone.status == "erased"
    plugins.data["lists"] = {"items": [{"item": "milk", "added_by": mine.id}]}
    again = await rights.erase(
        stone, world, lang="fr", yes_from=KEYBOARD
    )  # safe to run again, by id
    assert again.complete and world.household.find(mine.id) is None


async def test_a_plugin_holding_the_person_s_data_without_an_erase_tool_keeps_the_id(
    tmp_path: Path,
) -> None:
    plugins = Plugins({"notes": None}, no_erase=frozenset({"notes"}))
    world = stores(tmp_path, plugins)
    mine = world.household.add("Iota", "adult", "fr")
    plugins.data["notes"] = {"notes": [{"text": "x", "profile_id": mine.id}]}

    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)

    assert not report.complete and world.household.find(mine.id) is not None
    (notes,) = [r for r in report.results if r.store == "plugin notes"]
    assert (notes.status, notes.count, notes.detail) == ("failed", 1, "no erase tool")


async def test_without_plugins_the_erasure_keeps_the_id(tmp_path: Path) -> None:
    plugins = Plugins({"lists": None})  # could not be read
    world = stores(tmp_path, plugins)
    mine = world.household.add("Eta", "adult", "fr")
    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)
    assert not report.complete
    assert world.household.find(mine.id) is not None


def test_the_trial_log_names_the_speaker_by_id_and_the_household_otherwise(
    tmp_path: Path,
) -> None:
    log = TrialLog(tmp_path / "trial-log.md")
    for who in ("prf_01TEST", None):
        log.add(
            TurnRecord(conversation_id="c", ended_at=WHEN, lang="fr", question="q", profile_id=who)
        )
    rows = (tmp_path / "trial-log.md").read_text("utf-8").splitlines()[-2:]
    assert rows[0].split(" | ")[1] == "prf_01TEST" and rows[1].split(" | ")[1] == "household"
    assert log.of_person("prf_01TEST") == [rows[0]]


async def test_plugins_that_did_not_load_keep_the_id_and_fail_the_export(
    tmp_path: Path,
) -> None:
    world = stores(tmp_path, None)
    mine = world.household.add("Kappa", "adult", "fr")
    _, exported = await rights.export(mine, world, lang="fr")
    assert not exported.complete
    erased = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)
    assert not erased.complete and world.household.find(mine.id) is not None


async def test_a_locked_database_is_reported_and_the_erasure_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = stores(tmp_path, Plugins({}))
    mine = world.household.add("Rho", "adult", "fr")

    def busy(*args: object, **kwargs: object) -> int:
        raise sqlite3.OperationalError("database is locked")

    def household_busy(*args: object, **kwargs: object) -> int:
        raise OperationalError("DELETE", {}, Exception("database is locked"))

    monkeypatch.setattr(world.memory, "erase_person", busy)
    monkeypatch.setattr(world.household, "erase", household_busy)
    report = await rights.erase(mine, world, lang="fr", yes_from=KEYBOARD)
    failed = {r.store for r in report.results if r.status == "failed"}
    assert failed == {"memory", "household"} and not report.complete
