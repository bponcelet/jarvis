"""A person's right to their data: export and erasure across every store (ticket M3-01;
technical spec, sections 6 and 12).

The stores are the household database, the turn log, the trial log, the memory and each
plugin's own file (ADR 0018). Erasing spans them all and cannot be atomic: each store's
result is reported, and running it again finishes what was left.

Erasing a plugin's data goes through its hidden `erase` tool, which is irreversible: the
command's own "y/N" is its confirmation grant (M3-06). Each tool erases the person's own
records; those without an owner stay the household's. While a plugin's erasure is not
done (not running, failed, or no erase tool for the person's records), the profile stays
as a tombstone (its id, no name) so that running the command again finishes it.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sqlalchemy.exc import SQLAlchemyError

from jarvis.services.household.store import Household, Profile
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.events import ToolStatus

Status = Literal["done", "failed"]


@dataclass(frozen=True)
class StoreResult:
    store: str
    status: Status
    count: int = 0
    detail: str = ""


@dataclass
class Report:
    results: list[StoreResult] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return all(result.status == "done" for result in self.results)


@dataclass(frozen=True)
class Stores:
    household: Household
    turn_log: TurnLog
    trial_log: TrialLog
    memory: FactStore
    plugins: ToolRegistry | None  # None: the plugins could not start
    exports: Path  # where `export` writes its files: `erase` deletes the person's


def export_files(exports: Path, profile_id: str) -> list[Path]:
    return sorted(exports.glob(f"{profile_id}-*.json"))


async def export(profile: Profile, stores: Stores, *, lang: str) -> tuple[dict[str, Any], Report]:
    """Everything about the person, as JSON-ready data, and what each store answered."""
    report = Report()
    data: dict[str, Any] = {"household": stores.household.export(profile.id)}
    report.results.append(StoreResult("household", "done", _rows(data["household"])))
    turns = stores.turn_log.of_person(profile.id)
    data["turns"] = [turn.model_dump(mode="json") for turn in turns]
    report.results.append(StoreResult("turn log", "done", len(turns)))
    rows = stores.trial_log.of_person(profile.id)
    data["trials"] = rows
    report.results.append(StoreResult("trial log", "done", len(rows)))
    facts = stores.memory.of_person(profile.id)
    data["memory"] = [
        {"text": fact.text, "lang": fact.lang, "created_at": fact.created_at.isoformat()}
        for fact in facts
    ]
    report.results.append(StoreResult("memory", "done", len(facts)))
    data["plugins"] = {}
    if stores.plugins is None:
        report.results.append(StoreResult("plugins", "failed", detail="they did not load"))
    for plugin_id, outcome in await _plugin_exports(profile, stores, lang=lang):
        if outcome is None or outcome.status is not ToolStatus.DONE:
            detail = outcome.summary if outcome is not None else "did not start"
            report.results.append(StoreResult(f"plugin {plugin_id}", "failed", detail=detail))
            continue
        data["plugins"][plugin_id] = outcome.data
        report.results.append(StoreResult(f"plugin {plugin_id}", "done", _records(outcome.data)))
    return data, report


async def erase(profile: Profile, stores: Stores, *, lang: str, yes_from: str) -> Report:
    """Erase the person everywhere; report what could not be erased. `yes_from`: who
    said yes to it, the grant of each plugin's irreversible erase tool."""
    report = Report()
    left: list[str] = []
    steps: list[tuple[str, Callable[[], int]]] = [
        ("turn log", lambda: stores.turn_log.erase_person(profile.id)),
        ("trial log", lambda: stores.trial_log.erase_person(profile.id)),
        ("memory", lambda: stores.memory.erase_person(profile.id)),
        ("exports", lambda: _delete(export_files(stores.exports, profile.id))),
    ]
    for name, step in steps:
        result = _attempt(name, step)
        report.results.append(result)
        if result.status != "done":
            left.append(name)  # a file Jarvis held open: run the command again
    if stores.plugins is None:
        # Unknown: keep the id, so that the erasure can be finished.
        left.append("plugins")
        report.results.append(StoreResult("plugins", "failed", detail="they did not load"))
    for result in await _plugin_erasures(profile, stores, lang=lang, yes_from=yes_from):
        report.results.append(result)
        if result.status != "done":
            left.append(result.store)  # unknown or still there: keep the id
    household = _attempt(
        "household", lambda: stores.household.erase(profile.id, tombstone=bool(left))
    )
    report.results.insert(0, household)
    return report


async def _plugin_erasures(
    profile: Profile, stores: Stores, *, lang: str, yes_from: str
) -> list[StoreResult]:
    """Each plugin's erasure, through its erase tool; a plugin without one is read, and
    holding the person's own records, reported as not erased."""
    if stores.plugins is None:
        return []
    erasers = stores.plugins.erase_tools()
    results = []
    for plugin_id in sorted({*stores.plugins.export_tools(), *erasers}):
        store = f"plugin {plugin_id}"
        if plugin_id in erasers:
            outcome = await stores.plugins.erase(
                plugin_id, profile.id, lang=lang, yes_from=yes_from
            )
            if outcome is None or outcome.status is not ToolStatus.DONE:
                detail = outcome.summary if outcome is not None else "did not start"
                results.append(StoreResult(store, "failed", detail=detail))
            else:
                erased = (outcome.data or {}).get("erased")
                results.append(StoreResult(store, "done", erased if isinstance(erased, int) else 0))
            continue
        exported = await stores.plugins.export(plugin_id, profile.id, lang=lang)
        if exported is None or exported.status is not ToolStatus.DONE:
            results.append(StoreResult(store, "failed", detail="could not be read"))
        elif owned := _owned(exported.data, profile.id):
            results.append(StoreResult(store, "failed", owned, "no erase tool"))
        else:
            results.append(StoreResult(store, "done", 0))
    return results


async def _plugin_exports(profile: Profile, stores: Stores, *, lang: str) -> list[tuple[str, Any]]:
    if stores.plugins is None:
        return []
    return [
        (plugin_id, await stores.plugins.export(plugin_id, profile.id, lang=lang))
        for plugin_id in sorted(stores.plugins.export_tools())
    ]


def _attempt(store: str, step: Callable[[], int]) -> StoreResult:
    """One store's erasure; a failure is reported, and the others go on."""
    try:
        return StoreResult(store, "done", step())
    # Windows: the running Jarvis has the file open; SQLite: "database is locked".
    except (OSError, sqlite3.Error, SQLAlchemyError) as exc:
        return StoreResult(store, "failed", detail=type(exc).__name__)


def _delete(paths: list[Path]) -> int:
    for path in paths:
        path.unlink(missing_ok=True)
    return len(paths)


def _rows(tables: dict[str, list[Any]]) -> int:
    return sum(len(rows) for rows in tables.values())


def _records(data: dict[str, Any]) -> int:
    """How many records a plugin's export holds: the length of its lists."""
    return sum(len(value) for value in data.values() if isinstance(value, list))


OWNER_FIELDS = ("profile_id", "added_by")


def _owned(data: dict[str, Any], profile_id: str) -> int:
    """How many of a plugin's exported records are the person's own: those whose owner
    field holds their id. A record without one belongs to the household."""
    return sum(
        1
        for value in data.values()
        if isinstance(value, list)
        for record in value
        if isinstance(record, dict) and any(record.get(f) == profile_id for f in OWNER_FIELDS)
    )
