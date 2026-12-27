"""Profiles in the household database, the roles `policy` reads (ticket M3-01) and
the voiceprints speaker identification reads (M3-04).

Names are personal data: they live in this database only, never in logs, the repository
or tests. Everything else refers to a profile by its opaque id (`prf_` + ULID).
"""

from __future__ import annotations

import contextlib
import json
import logging
import secrets
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Any, cast, get_args
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
from sqlalchemy import Connection, Engine, delete, func, insert, or_, select, update
from sqlalchemy.exc import SQLAlchemyError
from ulid import ULID

from jarvis.services.household import schema
from jarvis.services.household.action_log import DEFAULT_WAIT_MS, ActionLog
from jarvis.services.household.database import Migrated, migrate, open_engine
from jarvis.services.policy.policy import (
    DEFAULT_PERMISSIONS,
    FIXED_CATEGORIES,
    LEVELS,
    Overrides,
    Role,
)
from jarvis.shared.events import Decision

log = logging.getLogger(__name__)

HOUSEHOLD_ID = "hh_1"  # one database per household (technical spec, section 6)
NAME_MAX = 80
LINK_CODE_S = 300  # how long a link code waits (M3-08, technical spec section 11)
LINK_WRONG_MAX = 10  # wrong codes in all that void the codes waiting


class ProfileError(ValueError):
    """A profile command that cannot be done; the message is for the operator."""


def new_id(prefix: str) -> str:
    return f"{prefix}_{ULID()}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Voiceprint:
    """One enrolled sample's embedding (never its audio)."""

    id: str
    profile_id: str
    vector: npt.NDArray[np.float32]
    duration_s: float
    quality: float
    model: str  # the encoder's model id; "" before M3-03
    created_at: str


@dataclass(frozen=True)
class NewVoiceprint:
    vector: npt.NDArray[np.float32]
    duration_s: float
    quality: float


@dataclass(frozen=True)
class LinkCode:
    """A code `jarvis telegram link` shows (M3-08): sent as `/link <code>` to the bot."""

    code: str  # six digits
    expires_at: str  # UTC, ISO 8601


@dataclass(frozen=True)
class LinkedAccount:
    """A parent's account on a channel, for an approval (M3-08): where to ask, whom."""

    external_id: str
    profile_id: str
    name: str
    lang: str


@dataclass(frozen=True)
class Profile:
    id: str
    name: str | None  # None once erased (a tombstone)
    role: Role
    lang: str
    status: str
    created_at: str


class Household:
    """The household database. `open` applies pending migrations first."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._roles = LiveRoles(engine)
        self._permissions = LivePermissions(engine)
        self._action_log = ActionLog(engine)
        self._pause = LivePause(engine)
        self._voices: dict[str, LiveVoiceprints] = {}
        self._voices_lock = threading.Lock()

    @classmethod
    def open(cls, url: str) -> tuple[Household, Migrated]:
        engine = open_engine(url)
        migrated = migrate(engine)
        return cls(engine), migrated

    def close(self) -> None:
        self._roles.close()
        self._permissions.close()
        self._pause.close()
        for voices in self._voice_views():
            voices.close()
        self.engine.dispose()

    def _changed(self) -> None:
        """This process wrote: the live views read again at their next use."""
        self._roles.invalidate()
        self._permissions.invalidate()
        self._pause.invalidate()
        for voices in self._voice_views():
            voices.invalidate()

    def _voice_views(self) -> list[LiveVoiceprints]:
        with self._voices_lock:  # another thread may add a model's view meanwhile
            return list(self._voices.values())

    @contextlib.contextmanager
    def _writing(self, wait_ms: int | None = None) -> Iterator[Connection]:
        """A write transaction that holds the write lock from its start (SQLite).
        `wait_ms`: how long to wait for that lock (pysqlite's 5 s by default)."""
        with self.engine.connect() as connection:
            raw: Any = None
            if wait_ms is not None and self.engine.dialect.name == "sqlite":
                raw = connection.connection.dbapi_connection
                raw.execute(f"PRAGMA busy_timeout={wait_ms}")
            try:
                connection.execution_options(sqlite_begin="IMMEDIATE")
                with connection.begin():
                    yield connection
            finally:
                if raw is not None:  # the pooled connection waits as before
                    with contextlib.suppress(sqlite3.Error):
                        raw.execute(f"PRAGMA busy_timeout={DEFAULT_WAIT_MS}")

    # Profiles

    def profiles(self, *, erased: bool = False) -> list[Profile]:
        query = select(schema.profile).order_by(schema.profile.c.created_at)
        if not erased:
            query = query.where(schema.profile.c.status == "active")
        with self.engine.connect() as connection:
            return [_profile(row) for row in connection.execute(query).mappings()]

    def find(self, name_or_id: str) -> Profile | None:
        """A profile by its name (case and spaces ignored) or its id, erased ones too."""
        key = _key(name_or_id)
        for found in self.profiles(erased=True):
            if found.id == name_or_id or (found.name is not None and _key(found.name) == key):
                return found
        return None

    def add(self, name: str, role: str, lang: str) -> Profile:
        name = _name(name)
        _role(role)
        if self.find(name) is not None:
            raise ProfileError("a profile already has this name")
        created = Profile(new_id("prf"), name, cast(Role, role), lang, "active", _now())
        with self._writing() as connection:
            self._ensure_household(connection)
            connection.execute(
                insert(schema.profile).values(
                    id=created.id,
                    household_id=HOUSEHOLD_ID,
                    name=created.name,
                    role=created.role,
                    lang=created.lang,
                    status=created.status,
                    created_at=created.created_at,
                )
            )
            self._log(
                "profile.add", {"profile_id": created.id, "role": role, "lang": lang}, connection
            )
        self._changed()
        return created

    def rename(self, name_or_id: str, new_name: str) -> Profile:
        found = self._active(name_or_id)
        new_name = _name(new_name)
        other = self.find(new_name)
        if other is not None and other.id != found.id:
            raise ProfileError("a profile already has this name")
        self._set(found.id, ("profile.rename", {"profile_id": found.id}), name=new_name)
        return self._active(found.id)

    def set_role(self, name_or_id: str, role: str) -> Profile:
        found = self._active(name_or_id)
        _role(role)
        self._set(found.id, ("profile.role", {"profile_id": found.id, "role": role}), role=role)
        self._changed()
        return self._active(found.id)

    def roles(self) -> LiveRoles:
        """Profile id -> role, for `policy`; a change made by another process (the
        `jarvis profile` commands) is seen at the next decision, without a restart."""
        return self._roles

    # Permissions (M3-05)

    def action_log(self) -> ActionLog:
        """Every decision and tool call (M3-05), for the registry; exported and erased
        with a profile."""
        return self._action_log

    def permissions(self) -> LivePermissions:
        """The cells a parent changed, for `policy`; a change made by another process
        (`jarvis permission set`) applies to the next decision, without a restart."""
        return self._permissions

    def set_permission(self, target: str, category: str, level: str) -> str:
        """Set the cell of `target` (a role, or a profile's name or id) for `category`;
        returns the target as stored (the role, or the profile id)."""
        if level not in LEVELS:
            raise ProfileError(f"the level is one of {', '.join(LEVELS)}")
        role, profile_id = self._target(target, category)
        with self._writing() as connection:
            connection.execute(_cell(role, profile_id, category, delete(schema.permission)))
            connection.execute(
                insert(schema.permission).values(
                    role=role, profile_id=profile_id, category=category, level=level
                )
            )
            cell = {"target": role or profile_id, "category": category, "level": level}
            self._log("permission.set", cell, connection)
        self._changed()
        return role or cast(str, profile_id)

    def reset_permission(self, target: str, category: str) -> bool:
        """Back to the table's cell; False when it was not changed."""
        role, profile_id = self._target(target, category)
        with self._writing() as connection:
            removed = connection.execute(
                _cell(role, profile_id, category, delete(schema.permission))
            ).rowcount
            if removed:
                cell = {"target": role or profile_id, "category": category}
                self._log("permission.reset", cell, connection)
        if removed:
            self._changed()
        return bool(removed)

    def changed_permissions(self) -> list[tuple[str, str, str]]:
        """(role or profile name, category, level) of every cell a parent changed."""
        names = {found.id: found.name or found.id for found in self.profiles()}
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(schema.permission).order_by(
                    schema.permission.c.role,
                    schema.permission.c.profile_id,
                    schema.permission.c.category,
                )
            ).mappings()
            return [
                (row["role"] or names.get(row["profile_id"], row["profile_id"]),
                 row["category"], row["level"])
                for row in rows
            ]  # fmt: skip

    def _target(self, target: str, category: str) -> tuple[str | None, str | None]:
        if category not in DEFAULT_PERMISSIONS:
            raise ProfileError(f"the category is one of {', '.join(DEFAULT_PERMISSIONS)}")
        if category in FIXED_CATEGORIES:
            raise ProfileError(f"{category} cannot be changed: stopping is never refused")
        if (role := target.strip().casefold()) in get_args(Role):  # no profile has its name
            return role, None
        return None, self._active(target).id

    def voices(self, model: str) -> LiveVoiceprints:
        """Active members' voiceprints of `model`, for speaker identification (M3-04);
        an enrolment by another process (`jarvis enrol`) is seen at the next turn."""
        with self._voices_lock:
            if model not in self._voices:
                self._voices[model] = LiveVoiceprints(self.engine, model)
            return self._voices[model]

    # Data rights (the household's own tables; plugins and logs: `rights`)

    # Voiceprints (M3-03)

    def voiceprints(self, profile_id: str | None = None) -> list[Voiceprint]:
        """Voiceprints of active profiles (one profile's, or all), oldest first."""
        query = (
            select(schema.voiceprint)
            .join(schema.profile, schema.profile.c.id == schema.voiceprint.c.profile_id)
            .where(schema.profile.c.status == "active")
            .order_by(schema.voiceprint.c.created_at, schema.voiceprint.c.id)
        )
        if profile_id is not None:
            query = query.where(schema.voiceprint.c.profile_id == profile_id)
        with self.engine.connect() as connection:
            return [_voiceprint(row) for row in connection.execute(query).mappings()]

    def enrol(
        self,
        profile_id: str,
        samples: list[NewVoiceprint],
        *,
        model: str,
        keep: int,
        reset: bool = False,
    ) -> int:
        """Store a finished enrolment in one transaction; returns the profile's count.

        The profile's voiceprints of another model are dropped (they are never compared
        again), and so are all its earlier ones with `reset`; then the oldest beyond
        `keep`. An interrupted enrolment stores nothing.
        """
        if len(samples) > keep:
            raise ValueError("an enrolment cannot hold more samples than are kept")
        found = self._active(profile_id)
        now = _now()
        table = schema.voiceprint
        with self._writing() as connection:
            mine = table.c.profile_id == found.id
            stale = mine if reset else mine & (table.c.model != model)
            connection.execute(delete(table).where(stale))
            for sample in samples:
                vector = np.asarray(sample.vector, np.float32).reshape(-1)
                connection.execute(
                    insert(table).values(
                        id=new_id("vp"),
                        profile_id=found.id,
                        vector=vector.tobytes(),
                        dimension=int(vector.size),
                        duration_s=float(sample.duration_s),
                        quality=float(sample.quality),
                        created_at=now,
                        model=model,
                    )
                )
            # Older enrolments first; the samples of one enrolment share their date, and
            # `enrol_samples <= max_voiceprints` (config) keeps them all.
            ids = [
                row.id
                for row in connection.execute(
                    select(table.c.id).where(mine).order_by(table.c.created_at, table.c.id)
                )
            ]
            if len(ids) > keep:
                connection.execute(delete(table).where(table.c.id.in_(ids[: len(ids) - keep])))
            enrolled = {"profile_id": found.id, "samples": len(samples), "reset": reset}
            self._log("voice.enrol", enrolled, connection)
        self._changed()
        return min(len(ids), keep)

    def to_enrol_again(self, model: str) -> list[Profile]:
        """Active profiles with voiceprints, none of them from `model`."""
        by_profile: dict[str, set[str]] = {}
        for print_ in self.voiceprints():
            by_profile.setdefault(print_.profile_id, set()).add(print_.model)
        return [
            found
            for found in self.profiles()
            if found.id in by_profile and model not in by_profile[found.id]
        ]

    def export(self, profile_id: str) -> dict[str, Any]:
        tables: dict[str, list[dict[str, Any]]] = {}
        with self.engine.connect() as connection:
            for table, column in (
                (schema.profile, schema.profile.c.id),
                (schema.voiceprint, schema.voiceprint.c.profile_id),
                (schema.permission, schema.permission.c.profile_id),
                (schema.channel_link, schema.channel_link.c.profile_id),
                (schema.link_code, schema.link_code.c.profile_id),
                (schema.action_log, schema.action_log.c.profile_id),
                (schema.approval, schema.approval.c.requested_by),
            ):
                mine = column == profile_id
                if table is schema.approval:  # those of its lines, those it answered (M3-08)
                    mine = or_(
                        mine,
                        schema.approval.c.answered_by == profile_id,
                        schema.approval.c.action_log_id.in_(
                            select(schema.action_log.c.id).where(
                                schema.action_log.c.profile_id == profile_id
                            )
                        ),
                    )
                rows = connection.execute(select(table).where(mine)).mappings()
                tables[table.name] = [_plain(dict(row)) for row in rows]
        return tables

    def erase(self, profile_id: str, *, tombstone: bool) -> int:
        """Delete everything about the profile; returns the rows deleted. With
        `tombstone`, the profile row stays, without a name, so the data plugins still
        hold under its id can be erased later (M3-06)."""
        logged = select(schema.action_log.c.id).where(schema.action_log.c.profile_id == profile_id)
        with self._writing() as connection:
            # The approvals it asked for, and those of its own action-log lines.
            count = connection.execute(
                delete(schema.approval).where(
                    or_(
                        schema.approval.c.requested_by == profile_id,
                        schema.approval.c.action_log_id.in_(logged),
                    )
                )
            ).rowcount
            for table, column in (
                (schema.action_log, schema.action_log.c.profile_id),
                (schema.channel_link, schema.channel_link.c.profile_id),
                (schema.link_code, schema.link_code.c.profile_id),
                (schema.permission, schema.permission.c.profile_id),
                (schema.voiceprint, schema.voiceprint.c.profile_id),
            ):
                count += connection.execute(delete(table).where(column == profile_id)).rowcount
            # Where it answered for someone else, the line stays without its id.
            connection.execute(
                update(schema.approval)
                .where(schema.approval.c.answered_by == profile_id)
                .values(answered_by="erased")
            )
            # Under the keyboard's id: the erased profile's own lines are gone above. As a
            # tombstone, some of its data is still to erase: not a whole erase yet.
            self._action_log.command(
                "profile.erase",
                {"profile_id": profile_id, "tombstone": tombstone},
                status="unverified" if tombstone else "done",
                summary="some stores are still to erase" if tombstone else "",
                connection=connection,
            )
            row = schema.profile.c.id == profile_id
            if tombstone:
                change = update(schema.profile).where(row).values(name=None, status="erased")
                connection.execute(change)  # its row stays: not counted
            else:
                count += connection.execute(delete(schema.profile).where(row)).rowcount
        if self.engine.dialect.name == "sqlite":
            # Out of the write-ahead log too, not only out of the tables.
            # The rows are gone: a checkpoint that fails is only a warning.
            try:
                with self.engine.connect() as connection:
                    result = connection.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)")
                    busy = result.scalar()
            except SQLAlchemyError as exc:
                busy = type(exc).__name__
            if busy:
                log.warning("erased rows wait in the write-ahead log (%s)", busy)
        self._changed()
        return count

    # The pause (M3-07)

    def hold_pause(self, now: datetime) -> None:
        """Pause Jarvis's own initiatives in this process at once, before the pause is
        written ("stop everything" by voice, M3-07): it holds even if the write fails,
        until `pause` commits, a resume, or the restart."""
        self._pause.hold(_stamp(now))

    def pause(self, *, now: datetime | None = None, wait_ms: int | None = None) -> str:
        """Pause Jarvis's own initiatives ("stop everything"); returns since when it is
        paused: a second pause keeps the first time. Not logged here: "stop everything"
        is a tool call, which the registry logs. `wait_ms`: how long to wait for the
        write lock; raises (`SQLAlchemyError`, `sqlite3.Error`) when it cannot be written."""
        with self._writing(wait_ms) as connection:
            self._ensure_household(connection)
            since = connection.execute(
                select(schema.household.c.paused_since).where(schema.household.c.id == HOUSEHOLD_ID)
            ).scalar()
            if not since:  # the time it was held, if it was: when it began ("" damaged)
                since = self._pause.held or _stamp(now or datetime.now(UTC))
                connection.execute(
                    update(schema.household)
                    .where(schema.household.c.id == HOUSEHOLD_ID)
                    .values(paused_since=since)
                )
        self._changed()
        self._pause.release()  # written, and read again: the database says it from now on
        return cast(str, since)

    def resume(self, *, logged: bool, wait_ms: int | None = None) -> str | None:
        """Lift the pause; returns since when it was paused, None if it was not (nothing
        changed). `logged`: from the keyboard (`jarvis resume`), one line in the change's
        own transaction; by voice the registry logs the call (store docstring of `_log`).
        `wait_ms`: how long to wait for the write lock, as `pause`. A write that fails
        lifts nothing: a pause held in memory only still holds (review of M3-07 PR 4)."""
        held = self._pause.held
        with self._writing(wait_ms) as connection:
            since = connection.execute(
                select(schema.household.c.paused_since).where(schema.household.c.id == HOUSEHOLD_ID)
            ).scalar()
            if since is not None:
                connection.execute(
                    update(schema.household)
                    .where(schema.household.c.id == HOUSEHOLD_ID)
                    .values(paused_since=None)
                )
                since = _readable(since)
                if logged:
                    self._log("resume", {"paused_since": since}, connection)
            elif held is not None and logged:  # held in memory only: lifted, and logged
                self._log("resume", {"paused_since": held}, connection)
        self._pause.release()  # committed: neither the row nor the hold pauses any more
        if since is None:
            return held  # a pause held in memory only (not written) was lifted too
        self._changed()
        return since

    def paused_since(self) -> str | None:
        """Since when Jarvis is paused (UTC, ISO 8601; "?" when damaged); None if it is
        not."""
        with self.engine.connect() as connection:
            since = connection.execute(
                select(schema.household.c.paused_since).where(schema.household.c.id == HOUSEHOLD_ID)
            ).scalar()
        return None if since is None else _readable(since)

    def pause_state(self) -> LivePause:
        """The pause, read often (each proposed initiative); a resume by another process
        (`jarvis resume`) is seen at the next read, without a restart."""
        return self._pause

    # Linking an account (M3-08, ADR 0021)

    def link_code(self, name_or_id: str, *, now: datetime | None = None) -> LinkCode:
        """A new 6-digit code for the profile, valid `LINK_CODE_S`; it replaces the
        profile's earlier one. From the keyboard (`jarvis telegram link`): logged without
        the code. `ProfileError` for a profile that is not active."""
        found = self._active(name_or_id)
        moment = now or datetime.now(UTC)
        table = schema.link_code
        with self._writing() as connection:
            status = connection.execute(
                select(schema.profile.c.status).where(schema.profile.c.id == found.id)
            ).scalar()
            if status != "active":  # erased meanwhile, by another process
                raise ProfileError("no such profile")
            connection.execute(
                delete(table).where(
                    or_(table.c.profile_id == found.id, table.c.expires_at <= _stamp(moment))
                )
            )
            waiting = set(connection.execute(select(table.c.code)).scalars())
            code = _new_code()
            while code in waiting:  # unique among the codes waiting
                code = _new_code()
            expires_at = _stamp(moment + timedelta(seconds=LINK_CODE_S))
            connection.execute(
                insert(table).values(
                    id=new_id("lnk"),
                    profile_id=found.id,
                    code=code,
                    expires_at=expires_at,
                    wrong=0,
                    created_at=_stamp(moment),
                )
            )
            self._log("telegram.link", {"profile_id": found.id}, connection)
        return LinkCode(code, expires_at)

    def use_link_code(
        self,
        code: str,
        channel: str,
        external_id: str,
        *,
        now: datetime | None = None,
        wait_ms: int | None = None,
    ) -> str | None:
        """`/link <code>` from an account: links it to the code's profile (an account
        linked before moves) and returns that profile's id, logged as that person. A
        code that waits for no one returns None and counts against every code waiting:
        `LINK_WRONG_MAX` in all void them; words that are not six digits (spaces
        aside, `link_code_words`) are not a try. The channel keeps the per-account
        count, by the same rule: a try only when `link_code_words` finds a code. `wait_ms`: how
        long to wait for the write lock; raises (`SQLAlchemyError`, `sqlite3.Error`)
        past it. It blocks: the running Jarvis calls it through `asyncio.to_thread`."""
        found = link_code_words(code)
        if found is None:
            return None
        code = found
        moment = _stamp(now or datetime.now(UTC))
        table = schema.link_code
        with self._writing(wait_ms) as connection:
            connection.execute(delete(table).where(table.c.expires_at <= moment))
            row = connection.execute(
                select(table.c.id, table.c.profile_id)
                .join(schema.profile, schema.profile.c.id == table.c.profile_id)
                .where(table.c.code == code, schema.profile.c.status == "active")
            ).first()
            if row is None:
                connection.execute(update(table).values(wrong=table.c.wrong + 1))
                connection.execute(delete(table).where(table.c.wrong >= LINK_WRONG_MAX))
                return None
            connection.execute(delete(table).where(table.c.id == row.id))
            links = schema.channel_link
            account = (links.c.channel == channel) & (links.c.external_id == external_id)
            before = connection.execute(select(links.c.profile_id).where(account)).scalar()
            connection.execute(delete(links).where(account))
            connection.execute(
                insert(links).values(
                    id=new_id("chl"),
                    profile_id=row.profile_id,
                    channel=channel,
                    external_id=external_id,
                    created_at=moment,
                )
            )
            moved = before is not None and before != row.profile_id
            self._action_log.channel_linked(
                row.profile_id, channel, moved=moved, connection=connection
            )
        return cast(str, row.profile_id)

    def links(self, channel: str) -> dict[str, int]:
        """How many accounts each profile has linked on `channel` (`profile list`)."""
        links = schema.channel_link
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(links.c.profile_id, func.count())
                .where(links.c.channel == channel)
                .group_by(links.c.profile_id)
            ).all()
        return {profile_id: count for profile_id, count in rows}

    def unlink(self, name_or_id: str, channel: str) -> int:
        """Remove every account linked to the profile on `channel` (a parent at the
        keyboard: a lost phone, an account linked by mistake), and its code waiting, if
        someone saw it: nothing can link the profile now. Returns how many accounts."""
        found = self._active(name_or_id)
        links = schema.channel_link
        with self._writing() as connection:
            connection.execute(
                delete(schema.link_code).where(schema.link_code.c.profile_id == found.id)
            )
            count = connection.execute(
                delete(links).where(links.c.profile_id == found.id, links.c.channel == channel)
            ).rowcount
            if count:
                self._log(
                    f"{channel}.unlink", {"profile_id": found.id, "accounts": count}, connection
                )
        return count

    def linked(self, channel: str, external_id: str) -> str | None:
        """The active profile the account is linked to, or None. Read at each message:
        a profile erased since is no one's."""
        links = schema.channel_link
        with self.engine.connect() as connection:
            found = connection.execute(
                select(links.c.profile_id)
                .join(schema.profile, schema.profile.c.id == links.c.profile_id)
                .where(
                    links.c.channel == channel,
                    links.c.external_id == external_id,
                    schema.profile.c.status == "active",
                )
            ).scalar()
        return cast(str | None, found)

    def parent_accounts(self, channel: str) -> list[LinkedAccount]:
        """The accounts linked on `channel` to profiles that are active parents now: the
        phones an approval is asked of (M3-08). A role changed since is seen here."""
        links, profile = schema.channel_link, schema.profile
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(links.c.external_id, profile.c.id, profile.c.name, profile.c.lang)
                .join(profile, profile.c.id == links.c.profile_id)
                .where(
                    links.c.channel == channel,
                    profile.c.status == "active",
                    profile.c.role == "parent",
                )
                .order_by(links.c.external_id)
            ).all()
        return [LinkedAccount(row[0], row[1], row[2] or "", row[3]) for row in rows]

    def _active(self, name_or_id: str) -> Profile:
        found = self.find(name_or_id)
        if found is None or found.status != "active":
            raise ProfileError("no such profile")
        return found

    def _set(self, profile_id: str, logged: tuple[str, dict[str, Any]], **values: str) -> None:
        with self._writing() as connection:
            connection.execute(
                update(schema.profile).where(schema.profile.c.id == profile_id).values(**values)
            )
            self._log(*logged, connection)

    def _log(self, tool: str, arguments: dict[str, Any], connection: Connection) -> None:
        """A change made from the keyboard, in its own transaction (M3-05): ids only.
        Every method that changes the household is the `jarvis` commands' only; a change
        from elsewhere (a voice, M3-07's resume) must log its own principal."""
        self._action_log.command(tool, arguments, connection=connection)

    @staticmethod
    def _ensure_household(connection: Any) -> None:
        exists = connection.execute(
            select(schema.household.c.id).where(schema.household.c.id == HOUSEHOLD_ID)
        ).first()
        if exists is None:
            connection.execute(insert(schema.household).values(id=HOUSEHOLD_ID, created_at=_now()))


class _Live[T]:
    """A read of the database kept in memory, and done again once the database changed.

    `policy` and speaker identification read synchronously and often: the result stays
    in memory and is read again when SQLite's `PRAGMA data_version` says another
    connection wrote (another process: the `jarvis profile` and `jarvis enrol`
    commands), or after `invalidate` (this process's own writes). Other databases are
    read at each use. An unreadable database gives None: the caller fails closed.
    """

    unreadable = "the household database is unreadable"  # logged once per failure

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._connection = engine.connect()  # reads only: deferred transactions
        self._lock = threading.Lock()  # one connection: one reader at a time
        self._version: int | None = None
        self._value: T | None = None
        self._failing = False

    def invalidate(self) -> None:
        with self._lock:
            self._version = None

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _load(self, connection: Connection) -> T:
        raise NotImplementedError

    def _fresh(self) -> T | None:
        """The value; None if the database cannot be read (logged once)."""
        with self._lock:
            try:
                version = None
                if self._engine.dialect.name == "sqlite":
                    version = self._connection.exec_driver_sql("PRAGMA data_version").scalar()
                    if version is not None and version == self._version:
                        return self._value
                value = self._load(self._connection)
            except SQLAlchemyError as exc:
                if not self._failing:
                    log.warning("%s (%s)", self.unreadable, type(exc).__name__)
                self._failing, self._version = True, None  # read again next time
                return None
            finally:
                with contextlib.suppress(SQLAlchemyError):
                    self._connection.rollback()  # end the read: the next sees new commits
            self._value = value
            self._version = cast(int | None, version)  # only once the value is loaded
            self._failing = False
            return value


class LiveRoles(_Live[dict[str, Role]], Mapping[str, Role]):
    """Profile id -> role of active profiles, for `policy`. Unreadable: every profile is
    a guest."""

    unreadable = "roles unreadable: every profile is a guest"

    def _load(self, connection: Connection) -> dict[str, Role]:
        rows = connection.execute(
            select(schema.profile.c.id, schema.profile.c.role).where(
                schema.profile.c.status == "active"
            )
        ).all()
        return {row.id: cast(Role, row.role) for row in rows}

    def current(self) -> dict[str, Role] | None:
        """Every role, read at once (`policy.CurrentRoles`); None while unreadable."""
        return self._fresh()

    def __getitem__(self, profile_id: str) -> Role:
        roles = self._fresh()
        if roles is None:
            return "guest"  # fail closed: never more rights than a guest's
        return roles[profile_id]

    def __contains__(self, profile_id: object) -> bool:
        roles = self._fresh()
        return roles is not None and profile_id in roles

    def __iter__(self) -> Iterator[str]:
        return iter(self._fresh() or {})  # nothing known while unreadable

    def __len__(self) -> int:
        return len(self._fresh() or {})


class LivePermissions(_Live[Overrides]):
    """The cells a parent changed, for `policy` (M3-05). Called, it gives None while
    the database is unreadable: `policy` then denies every call."""

    unreadable = "permissions unreadable: every call is denied"

    def _load(self, connection: Connection) -> Overrides:
        roles: dict[tuple[Role, str], Decision] = {}
        profiles: dict[tuple[str, str], Decision] = {}
        for row in connection.execute(select(schema.permission)).mappings():
            level = LEVELS.get(row["level"], Decision.DENIED)  # a bad cell: denied
            if row["role"] is not None:
                roles[(cast(Role, row["role"]), row["category"])] = level
            else:
                profiles[(row["profile_id"], row["category"])] = level
        return Overrides(MappingProxyType(roles), MappingProxyType(profiles))

    def __call__(self) -> Overrides | None:
        return self._fresh()


class LivePause(_Live[str]):
    """Since when Jarvis is paused ("" when it is not). Unreadable, it counts as paused:
    no initiative while it is unknown whether a parent stopped them (M3-07). A pause
    held in memory (`hold`, before it is written) counts too."""

    unreadable = "the pause is unreadable: Jarvis's own initiatives wait"

    def __init__(self, engine: Engine) -> None:
        super().__init__(engine)
        self._held: str | None = None

    def hold(self, since: str) -> None:
        if self._held is None:
            self._held = since

    def release(self) -> None:
        self._held = None

    @property
    def held(self) -> str | None:
        """Since when it is held in memory, not yet written (None: not held)."""
        return self._held

    def _load(self, connection: Connection) -> str:
        since = connection.execute(
            select(schema.household.c.paused_since).where(schema.household.c.id == HOUSEHOLD_ID)
        ).scalar()
        # "" is "not paused" here: a damaged empty time is paused, its time unknown.
        return "" if since is None else _readable(since)

    def paused(self) -> bool:
        held = self._held  # read first: a write releases it only once it can be read
        since = self._fresh()
        return held is not None or since is None or since != ""

    def since(self) -> str | None:
        """Since when (UTC, ISO 8601): written, else held; "?" when what is written is
        damaged (empty, not text); None if not paused, or unreadable and not held. Check
        `paused()` first."""
        return self._fresh() or self._held


def _readable(since: Any) -> str:
    """A pause's stored time as text: "?" when it is damaged (empty, or not text, which
    only a hand edit writes); still a pause (M3-07)."""
    return since if isinstance(since, str) and since else "?"


def link_code_words(words: str) -> str | None:
    """The code in `/link <words>`: six ASCII digits, spaces aside; None when the words
    are not a try at a code (M3-08: neither count counts them)."""
    code = "".join(words.split())
    return code if len(code) == 6 and code.isascii() and code.isdigit() else None


def _new_code() -> str:
    return f"{secrets.randbelow(10**6):06d}"


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def local_minute(moment: str, timezone: str) -> str:
    """A stored UTC moment in the household's time, to the minute: "2026-12-26 08:30";
    one without a zone is UTC; a damaged one is "an unknown time" (still a pause)."""
    try:
        parsed = datetime.fromisoformat(moment)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(ZoneInfo(timezone)).strftime("%Y-%m-%d %H:%M")
    except (ValueError, OverflowError, TypeError):
        return "an unknown time"


def _cell(role: str | None, profile_id: str | None, category: str, statement: Any) -> Any:
    """`statement` on one cell: NULLs are never equal in a UNIQUE constraint, so a
    cell is replaced by delete then insert."""
    table = schema.permission
    target = table.c.role == role if role is not None else table.c.profile_id == profile_id
    return statement.where(target, table.c.category == category)


@dataclass(frozen=True)
class EnrolledVoice:
    """A member's voiceprints of one model, as identification compares them (M3-04)."""

    role: Role
    vectors: npt.NDArray[np.float32]  # one unit-length row per voiceprint, oldest first


@dataclass(frozen=True)
class HouseholdVoices:
    """The members' voiceprints of one model (read-only), and whether an active member
    has voiceprints of another model only. Such a member must enrol again: until then
    their voice could only be compared with the others', and be taken for one of them,
    so identification treats every voice as a guest's."""

    members: Mapping[str, EnrolledVoice]
    other_model: bool


class LiveVoiceprints(_Live[HouseholdVoices]):
    """The active members' voiceprints of `model`. Called, it gives None while the
    database is unreadable: identification then fails closed (a guest). Voiceprints of
    another model are never compared (ADR 0020)."""

    unreadable = "voiceprints unreadable: every voice is a guest"

    def __init__(self, engine: Engine, model: str) -> None:
        super().__init__(engine)
        self.model = model

    def _load(self, connection: Connection) -> HouseholdVoices:
        voiceprint, profile = schema.voiceprint, schema.profile
        rows = connection.execute(
            select(voiceprint.c.profile_id, voiceprint.c.vector, voiceprint.c.model, profile.c.role)
            .join(profile, profile.c.id == voiceprint.c.profile_id)
            .where(profile.c.status == "active")
            .order_by(voiceprint.c.created_at, voiceprint.c.id)
        ).all()
        grouped: dict[str, tuple[Role, list[npt.NDArray[np.float32]]]] = {}
        stale: set[str] = set()  # members with voiceprints of another model
        for row in rows:
            if row.model != self.model:
                stale.add(row.profile_id)
                continue
            vector = np.frombuffer(row.vector, dtype=np.float32)
            grouped.setdefault(row.profile_id, (cast(Role, row.role), []))[1].append(vector)
        members = {}
        for profile_id, (role, vectors) in grouped.items():
            stacked = np.stack(vectors)  # a copy, never written again
            stacked.setflags(write=False)
            members[profile_id] = EnrolledVoice(role, stacked)
        return HouseholdVoices(MappingProxyType(members), bool(stale - members.keys()))

    def __call__(self) -> HouseholdVoices | None:
        return self._fresh()


def _profile(row: Any) -> Profile:
    return Profile(
        row["id"],
        row["name"],
        cast(Role, row["role"]),
        row["lang"],
        row["status"],
        row["created_at"],
    )


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _name(name: str) -> str:
    name = " ".join(name.split())
    if not name or len(name) > NAME_MAX:
        raise ProfileError(f"a name has 1 to {NAME_MAX} characters")
    if name.casefold() in get_args(Role):  # `jarvis permission set child …` is the role's
        raise ProfileError("a name cannot be a role's")
    if name.casefold() == "keyboard":  # `jarvis log` names the keyboard so
        raise ProfileError("a name cannot be the keyboard's")
    return name


def _role(role: str) -> None:
    if role not in get_args(Role):
        raise ProfileError(f"the role is one of {', '.join(get_args(Role))}")


def _voiceprint(row: Any) -> Voiceprint:
    return Voiceprint(
        id=row["id"],
        profile_id=row["profile_id"],
        vector=np.frombuffer(row["vector"], dtype=np.float32).copy(),
        duration_s=row["duration_s"],
        quality=row["quality"],
        model=row["model"],
        created_at=row["created_at"],
    )


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    """A row as JSON can hold it: a voiceprint's vector as its float32 numbers."""
    vector = row.get("vector")
    if isinstance(vector, bytes):
        row["vector"] = np.frombuffer(vector, dtype=np.float32).round(6).tolist()
    plain: dict[str, Any] = json.loads(json.dumps(row, default=str))
    return plain
