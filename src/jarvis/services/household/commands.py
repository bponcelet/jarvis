"""`jarvis profile`: the household's profiles from the keyboard (ticket M3-01).

    jarvis profile add <name> --role <role> [--lang fr]
    jarvis profile list
    jarvis profile rename <name> <new name>
    jarvis profile role <name> <role>
    jarvis profile export <name or id>
    jarvis profile erase <name or id>

Messages are for the operator (English), not the family. Names are printed here, on the
operator's console, and never logged.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from sqlalchemy.exc import SQLAlchemyError

from jarvis.backends.factory import speaker_model_id
from jarvis.services.household import rights
from jarvis.services.household.database import MigrationError, where
from jarvis.services.household.store import Household, Profile, ProfileError
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig

USAGE = (
    "use `profile add <name> --role <role> [--lang fr]`, `profile list`, "
    "`profile rename <name> <new name>`, `profile role <name> <role>`, "
    "`profile export <name>` or `profile erase <name>`"
)

PERMISSION_USAGE = (
    "use `permission set <role|name> <category> allowed|approval|denied`, "
    "`permission reset <role|name> <category>` or `permission list`"
)

Plugins = Callable[[JarvisConfig], AbstractAsyncContextManager[ToolRegistry | None]]


@asynccontextmanager
async def data_plugins(config: JarvisConfig) -> AsyncIterator[ToolRegistry | None]:
    """The plugins, started for their data only: maybe beside a running Jarvis, they
    restore, ring and report nothing (`data_only`). None if they cannot load."""
    from jarvis.services.tool_hub.plugin import PluginServices
    from jarvis.services.tool_hub.stdio import PluginHost

    host = PluginHost(config, data_only=True)
    try:
        try:
            # The table's `Policy`, without the cells a parent changed: export and erase
            # are hidden tools, decided on the table, and no cell blocks a person's data
            # rights (M3-05).
            registry = ToolRegistry.load(PluginServices(config=config), host=host)
        except Exception as exc:  # reported per store: the rest of the command goes on
            print(f"jarvis: the plugins did not load ({type(exc).__name__})", file=sys.stderr)
            yield None
            return
        try:
            yield registry
        finally:
            await registry.aclose()
    finally:
        await host.aclose()


async def profile_command(
    config: JarvisConfig,
    words: Sequence[str],
    *,
    role: str | None = None,
    lang: str | None = None,
    out: TextIO = sys.stdout,
    ask: Callable[[str], str] = input,
    plugins: Plugins = data_plugins,
) -> int:
    """Run one `jarvis profile` command; returns the exit code."""
    if not words:
        print(f"jarvis: {USAGE}", file=sys.stderr)
        return 2
    action, rest = words[0], list(words[1:])
    try:
        home, migrated = Household.open(config.database.url.get_secret_value())
    except MigrationError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"jarvis: the database could not be opened ({type(exc).__name__})", file=sys.stderr)
        return 1
    if migrated.kept is not None:
        print(
            f"jarvis: delete the backup by hand, it holds every profile: {migrated.kept}",
            file=sys.stderr,
        )
    try:
        if action == "add" and rest and role:
            if lang is not None and lang not in config.languages:
                raise ProfileError(f"the language is one of {', '.join(config.languages)}")
            added = home.add(" ".join(rest), role, lang or config.languages[0])
            print(f"Added {added.id} ({added.role}) to {_where(config)}", file=out)
        elif action == "list" and not rest:
            _list(home, out, speaker_model_id(config))
        elif action == "rename" and len(rest) == 2:
            renamed = home.rename(rest[0], rest[1])
            print(f"Renamed {renamed.id}", file=out)
        elif action == "role" and len(rest) >= 2:
            changed = home.set_role(" ".join(rest[:-1]), rest[-1])
            print(f"{changed.id} is now {changed.role}", file=out)
        elif action in ("export", "erase") and rest:
            found = home.find(" ".join(rest))
            if found is None or (action == "export" and found.status != "active"):
                raise ProfileError("no such profile")
            stores = _Stores(config, home)
            try:
                if action == "export":
                    return await _export(found, stores, config, plugins, out)
                return await _erase(found, stores, config, plugins, out, ask)
            finally:
                stores.memory.close()
        else:
            print(f"jarvis: {USAGE}", file=sys.stderr)
            return 2
    except ProfileError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    except (SQLAlchemyError, sqlite3.Error) as exc:  # e.g. locked: run it again
        print(f"jarvis: the database could not be used ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        home.close()
    return 0


class _Stores:
    def __init__(self, config: JarvisConfig, home: Household) -> None:
        self.household = home
        self.exports = Path(config.database.exports_dir)  # data/ is never committed
        self.turn_log = TurnLog(config.turn_log.path)
        self.trial_log = TrialLog(config.trial_log.path)
        self.memory = FactStore(config.memory.db_path)

    def with_plugins(self, registry: ToolRegistry | None) -> rights.Stores:
        return rights.Stores(
            self.household, self.turn_log, self.trial_log, self.memory, registry, self.exports
        )


def _list(home: Household, out: TextIO, model: str) -> None:
    """Each profile, and its voice: samples of the current model, or enrol again."""
    profiles = home.profiles()
    if not profiles:
        print("No profile yet: `jarvis profile add <name> --role <role>`", file=out)
    prints = home.voiceprints()
    for profile in profiles:
        mine = [p for p in prints if p.profile_id == profile.id]
        current = sum(p.model == model for p in mine)
        if current:
            voice = f"voice: {current} samples"
        elif mine:
            voice = "voice: enrol again (another model)"
        else:
            voice = "voice: not enrolled"
        print(
            f"{profile.id}  {profile.role:<6}  {profile.lang}  {profile.name}  ({voice})", file=out
        )


async def _export(
    profile: Profile, stores: _Stores, config: JarvisConfig, plugins: Plugins, out: TextIO
) -> int:
    async with plugins(config) as registry:
        data, report = await rights.export(
            profile, stores.with_plugins(registry), lang=profile.lang
        )
    _report(report, out)
    stores.exports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = stores.exports / f"{profile.id}-{stamp}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported to {path}", file=out)
    return 0 if report.complete else 1


async def _erase(
    profile: Profile,
    stores: _Stores,
    config: JarvisConfig,
    plugins: Plugins,
    out: TextIO,
    ask: Callable[[str], str],
) -> int:
    who = profile.name or profile.id
    try:
        answer = ask(f"Erase everything about {who} ({profile.id})? This cannot be undone. [y/N] ")
    except EOFError:  # no console to answer: nothing is erased
        answer = ""
    # Windows PowerShell 5.1 starts piped text with a byte order mark ("y" | jarvis ...).
    if answer.replace("\ufeff", "").strip().casefold() not in ("y", "yes", "o", "oui"):
        print("Nothing erased.", file=out)
        return 1
    async with plugins(config) as registry:
        report = await rights.erase(profile, stores.with_plugins(registry), lang=profile.lang)
    _report(report, out)
    if not report.complete:
        print(
            f"{profile.id} is kept without its name until the rest is erased: "
            f"run `jarvis profile erase {profile.id}` again (plugins: with M3-06)",
            file=out,
        )
        return 1
    print(f"Erased {profile.id} everywhere.", file=out)
    return 0


def _report(report: rights.Report, out: TextIO) -> None:
    for result in report.results:
        detail = f" ({result.detail})" if result.detail else ""
        print(f"  {result.store}: {result.status}, {result.count}{detail}", file=out)


def _where(config: JarvisConfig) -> str:
    from sqlalchemy import make_url

    return where(make_url(config.database.url.get_secret_value()))


def permission_command(
    config: JarvisConfig, words: Sequence[str], *, out: TextIO = sys.stdout
) -> int:
    """Run one `jarvis permission` command (M3-05); returns the exit code. A running
    Jarvis applies a change to its next decision."""
    action, rest = (words[0], list(words[1:])) if words else ("", [])
    if not (
        (action == "set" and len(rest) >= 3)
        or (action == "reset" and len(rest) >= 2)
        or (action == "list" and not rest)
    ):
        print(f"jarvis: {PERMISSION_USAGE}", file=sys.stderr)
        return 2
    try:
        home, _ = Household.open(config.database.url.get_secret_value())
    except MigrationError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"jarvis: the database could not be opened ({type(exc).__name__})", file=sys.stderr)
        return 1
    try:
        if action == "set":
            target, category, level = " ".join(rest[:-2]), rest[-2], rest[-1]
            stored = home.set_permission(target, category, level)
            print(f"{stored}: {category} is now {level}", file=out)
        elif action == "reset":
            target, category = " ".join(rest[:-1]), rest[-1]
            changed = home.reset_permission(target, category)
            print(
                f"{target}: {category} is back to the table's"
                if changed
                else f"{target}: {category} was not changed",
                file=out,
            )
        else:
            cells = home.changed_permissions()
            for target, category, level in cells:
                print(f"{target}  {category}  {level}", file=out)
            if not cells:
                print("No change to the permission table.", file=out)
    except ProfileError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    except (SQLAlchemyError, sqlite3.Error) as exc:  # e.g. locked: run it again
        print(f"jarvis: the database could not be used ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        home.close()
    return 0
