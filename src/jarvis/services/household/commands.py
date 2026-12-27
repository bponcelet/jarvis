"""`jarvis profile`: the household's profiles from the keyboard (ticket M3-01).

    jarvis profile add <name> --role <role> [--lang fr]
    jarvis profile list
    jarvis profile rename <name> <new name>
    jarvis profile role <name> <role>
    jarvis profile export <name or id>
    jarvis profile erase <name or id>
    jarvis log [--today] [--name <name>]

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
from zoneinfo import ZoneInfo

from sqlalchemy.exc import SQLAlchemyError

from jarvis.backends.factory import speaker_model_id
from jarvis.services.household import rights
from jarvis.services.household.action_log import GUEST
from jarvis.services.household.database import MigrationError, where
from jarvis.services.household.store import Household, Profile, ProfileError, local_minute
from jarvis.services.memory.store import FactStore
from jarvis.services.orchestrator.trial_log import TrialLog
from jarvis.services.orchestrator.turn_log import TurnLog
from jarvis.services.policy.policy import KEYBOARD
from jarvis.services.tool_hub.audit import ActionLogError, ActionRecorder
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.config import JarvisConfig
from jarvis.shared.i18n import t

USAGE = (
    "use `profile add <name> --role <role> [--lang fr]`, `profile list`, "
    "`profile rename <name> <new name>`, `profile role <name> <role>`, "
    "`profile export <name>` or `profile erase <name>`"
)

PERMISSION_USAGE = (
    "use `permission set <role|name> <category> allowed|approval|denied`, "
    "`permission reset <role|name> <category>` or `permission list`"
)

TELEGRAM_USAGE = "use `telegram link <name>` or `telegram unlink <name>`"


def held_elsewhere(lang: str) -> str:
    """`jarvis resume` runs in a process of its own: it cannot see a pause a running
    Jarvis holds in memory only. The hint names the household's own word for it."""
    word = t("intent.resume", lang).split("|")[0].strip()
    return (
        "Jarvis is not paused. If a running Jarvis could not save its pause, a parent "
        f'lifts it by voice ("{word}"), or it ends when Jarvis restarts.'
    )


Plugins = Callable[
    [JarvisConfig, ActionRecorder | None], AbstractAsyncContextManager[ToolRegistry | None]
]


@asynccontextmanager
async def data_plugins(
    config: JarvisConfig, action_log: ActionRecorder | None = None
) -> AsyncIterator[ToolRegistry | None]:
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
            # Their calls are logged as the keyboard's (M3-05).
            registry = ToolRegistry.load(
                PluginServices(config=config), host=host, action_log=action_log
            )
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
    linked = home.links("telegram")
    for profile in profiles:
        mine = [p for p in prints if p.profile_id == profile.id]
        current = sum(p.model == model for p in mine)
        if current:
            voice = f"voice: {current} samples"
        elif mine:
            voice = "voice: enrol again (another model)"
        else:
            voice = "voice: not enrolled"
        if accounts := linked.get(profile.id, 0):
            voice += f"; Telegram: {accounts} account{'s' if accounts > 1 else ''}"
        print(
            f"{profile.id}  {profile.role:<6}  {profile.lang}  {profile.name}  ({voice})", file=out
        )


async def _export(
    profile: Profile, stores: _Stores, config: JarvisConfig, plugins: Plugins, out: TextIO
) -> int:
    async with plugins(config, stores.household.action_log()) as registry:
        data, report = await rights.export(
            profile, stores.with_plugins(registry), lang=profile.lang
        )
    _report(report, out)
    # Logged before the file exists: an export the log cannot record is not written.
    try:
        stores.household.action_log().command(
            "profile.export",
            {"profile_id": profile.id},
            status="done" if report.complete else "failed",
            summary="" if report.complete else "incomplete: some stores could not export",
        )
    except ActionLogError as exc:
        print(f"jarvis: {exc}; nothing exported, run it again", file=sys.stderr)
        return 1
    stores.exports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = stores.exports / f"{profile.id}-{stamp}.json"
    try:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"jarvis: the export could not be written ({type(exc).__name__})", file=sys.stderr)
        return 1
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
    async with plugins(config, stores.household.action_log()) as registry:
        report = await rights.erase(
            profile, stores.with_plugins(registry), lang=profile.lang, yes_from=KEYBOARD
        )  # the y/N above
    _report(report, out)
    if not report.complete:
        print(
            f"{profile.id} is kept without its name until the rest is erased: "
            f"run `jarvis profile erase {profile.id}` again",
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


def resume_command(config: JarvisConfig, *, out: TextIO | None = None) -> int:
    """`jarvis resume`: lift the pause "stop everything" set (M3-07), from the keyboard
    (a parent's, as every command). A running Jarvis sees it at its next read. Returns
    the exit code."""
    out = out or sys.stdout
    try:
        home, _ = Household.open(config.database.url.get_secret_value())
    except MigrationError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"jarvis: the database could not be opened ({type(exc).__name__})", file=sys.stderr)
        return 1
    try:
        since = home.resume(logged=True)
    except (SQLAlchemyError, sqlite3.Error) as exc:  # e.g. locked: run it again
        print(f"jarvis: the database could not be used ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        home.close()
    if since is None:
        print(held_elsewhere(config.languages[0]), file=out)
        return 0
    local = local_minute(since, config.household.timezone)
    print(f"Resumed: paused since {local} ({config.household.timezone}).", file=out)
    return 0


def log_command(
    config: JarvisConfig,
    *,
    today: bool = False,
    name: str | None = None,
    out: TextIO | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> int:
    """`jarvis log`: the action log, for a parent at the keyboard (M3-05); the latest
    500 lines, oldest first, in the household's time. `--name` takes a member (their
    lines, and the keyboard's about them: kept after an erase, under their id),
    `keyboard` or `guest`. Returns the exit code."""
    out = out or sys.stdout  # the console now, not when this module was imported
    try:
        home, _ = Household.open(config.database.url.get_secret_value())
    except MigrationError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"jarvis: the database could not be opened ({type(exc).__name__})", file=sys.stderr)
        return 1
    zone = ZoneInfo(config.household.timezone)
    try:
        profile_id = None
        if name is not None:
            wanted = name.strip().casefold()
            found = home.find(name)
            if wanted in ("keyboard", GUEST):
                profile_id = KEYBOARD if wanted == "keyboard" else GUEST
            elif found is not None:
                profile_id = found.id
            elif name.strip().startswith("prf_"):  # erased without a tombstone: its id
                profile_id = name.strip()
            else:
                print("jarvis: no such profile", file=sys.stderr)
                return 2
        since = None
        if today:
            midnight = now().astimezone(zone).replace(hour=0, minute=0, second=0, microsecond=0)
            since = midnight.astimezone(UTC).isoformat(timespec="milliseconds")
        about = profile_id not in (None, KEYBOARD, GUEST)
        lines = home.action_log().lines(since=since, profile_id=profile_id, about=about)
        names = {found.id: found.name or found.id for found in home.profiles(erased=True)}
    except (SQLAlchemyError, sqlite3.Error) as exc:
        print(f"jarvis: the database could not be used ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        home.close()
    for line in lines:
        when = datetime.fromisoformat(line.at).astimezone(zone).strftime("%Y-%m-%d %H:%M:%S")
        who = (
            "keyboard"
            if line.profile_id == KEYBOARD
            else GUEST
            if line.profile_id is None
            else names.get(line.profile_id, line.profile_id)
        )
        arguments = json.dumps(line.arguments, ensure_ascii=False) if line.arguments else "-"
        fields = (when, who, line.tool, line.decision, line.status, line.summary or "-", arguments)
        print("  ".join(fields), file=out)
    if not lines:
        print("No action logged.", file=out)
    return 0


def telegram_command(
    config: JarvisConfig,
    words: Sequence[str],
    *,
    out: TextIO | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> int:
    """`jarvis telegram link <name>` (M3-08, ADR 0021), from a parent's keyboard: a code
    the person sends to the bot within 5 minutes. The running Jarvis reads the bot, not
    this command. `jarvis telegram unlink <name>` removes the profile's accounts.
    Returns the exit code."""
    out = out or sys.stdout
    if len(words) < 2 or words[0] not in ("link", "unlink"):
        print(f"jarvis: {TELEGRAM_USAGE}", file=sys.stderr)
        return 2
    name = " ".join(words[1:])
    try:
        home, _ = Household.open(config.database.url.get_secret_value())
    except MigrationError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"jarvis: the database could not be opened ({type(exc).__name__})", file=sys.stderr)
        return 1
    try:
        if words[0] == "unlink":
            count = home.unlink(name, "telegram")  # `ProfileError` for an unknown name
            found = home.find(name)
            plural = "s" if count != 1 else ""
            shown = found.name if found is not None and found.name else name
            print(f"{shown}: {count} Telegram account{plural} unlinked.", file=out)
            return 0
        issued = home.link_code(name, now=now())
    except ProfileError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except (SQLAlchemyError, sqlite3.Error) as exc:  # e.g. locked: run it again
        print(f"jarvis: the database could not be used ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        home.close()
    until = local_minute(issued.expires_at, config.household.timezone).split(" ")[1]
    zone = config.household.timezone
    print(
        f"From that person's Telegram account, send this to the household's bot "
        f"until {until} ({zone}):\n\n    /link {issued.code}\n\n"
        "Jarvis must be running: it reads the bot, this command does not.",
        file=out,
    )
    if config.telegram.token is None:
        print(
            "JARVIS__TELEGRAM__TOKEN is not set: the bot is not read, and nothing will "
            "read the code. Add the token to .env, then start Jarvis.",
            file=out,
        )
    return 0
