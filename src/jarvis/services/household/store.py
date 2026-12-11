"""Profiles in the household database, and the roles `policy` reads (ticket M3-01).

Names are personal data: they live in this database only, never in logs, the repository
or tests. Everything else refers to a profile by its opaque id (`prf_` + ULID).
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast, get_args

from sqlalchemy import Engine, delete, insert, select, update
from ulid import ULID

from jarvis.services.household import schema
from jarvis.services.household.database import Migrated, migrate, open_engine
from jarvis.services.policy.policy import Role

HOUSEHOLD_ID = "hh_1"  # one database per household (technical spec, section 6)
NAME_MAX = 80


class ProfileError(ValueError):
    """A profile command that cannot be done; the message is for the operator."""


def new_id(prefix: str) -> str:
    return f"{prefix}_{ULID()}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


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

    @classmethod
    def open(cls, url: str) -> tuple[Household, Migrated]:
        engine = open_engine(url)
        migrated = migrate(engine)
        return cls(engine), migrated

    def close(self) -> None:
        self._roles.close()
        self.engine.dispose()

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
        with self.engine.begin() as connection:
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
        self._roles.invalidate()
        return created

    def rename(self, name_or_id: str, new_name: str) -> Profile:
        found = self._active(name_or_id)
        new_name = _name(new_name)
        other = self.find(new_name)
        if other is not None and other.id != found.id:
            raise ProfileError("a profile already has this name")
        self._set(found.id, name=new_name)
        return self._active(found.id)

    def set_role(self, name_or_id: str, role: str) -> Profile:
        found = self._active(name_or_id)
        _role(role)
        self._set(found.id, role=role)
        self._roles.invalidate()
        return self._active(found.id)

    def roles(self) -> LiveRoles:
        """Profile id -> role, for `policy`; a change made by another process (the
        `jarvis profile` commands) is seen at the next decision, without a restart."""
        return self._roles

    # Data rights (the household's own tables; plugins and logs: `rights`)

    def export(self, profile_id: str) -> dict[str, Any]:
        tables: dict[str, list[dict[str, Any]]] = {}
        with self.engine.connect() as connection:
            for table, column in (
                (schema.profile, schema.profile.c.id),
                (schema.voiceprint, schema.voiceprint.c.profile_id),
                (schema.permission, schema.permission.c.profile_id),
                (schema.channel_link, schema.channel_link.c.profile_id),
                (schema.action_log, schema.action_log.c.profile_id),
                (schema.approval, schema.approval.c.requested_by),
            ):
                rows = connection.execute(select(table).where(column == profile_id)).mappings()
                tables[table.name] = [_plain(dict(row)) for row in rows]
        return tables

    def erase(self, profile_id: str, *, tombstone: bool) -> int:
        """Delete everything about the profile; returns the rows deleted. With
        `tombstone`, the profile row stays, without a name, so the data plugins still
        hold under its id can be erased later (M3-06)."""
        count = 0
        with self.engine.begin() as connection:
            approvals = connection.execute(
                select(schema.approval.c.id).where(schema.approval.c.requested_by == profile_id)
            ).all()
            # The approvals it asked for go with their action-log lines (cascade).
            count += len(approvals)
            for table, column in (
                (schema.action_log, schema.action_log.c.profile_id),
                (schema.channel_link, schema.channel_link.c.profile_id),
                (schema.permission, schema.permission.c.profile_id),
                (schema.voiceprint, schema.voiceprint.c.profile_id),
            ):
                count += connection.execute(delete(table).where(column == profile_id)).rowcount
            connection.execute(
                delete(schema.approval).where(schema.approval.c.requested_by == profile_id)
            )
            # Where it answered for someone else, the line stays without its id.
            connection.execute(
                update(schema.approval)
                .where(schema.approval.c.answered_by == profile_id)
                .values(answered_by="erased")
            )
            if tombstone:
                connection.execute(
                    update(schema.profile)
                    .where(schema.profile.c.id == profile_id)
                    .values(name=None, status="erased")
                )
            else:
                connection.execute(delete(schema.profile).where(schema.profile.c.id == profile_id))
            count += 1
        self._roles.invalidate()
        return count

    def _active(self, name_or_id: str) -> Profile:
        found = self.find(name_or_id)
        if found is None or found.status != "active":
            raise ProfileError("no such profile")
        return found

    def _set(self, profile_id: str, **values: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                update(schema.profile).where(schema.profile.c.id == profile_id).values(**values)
            )

    @staticmethod
    def _ensure_household(connection: Any) -> None:
        exists = connection.execute(
            select(schema.household.c.id).where(schema.household.c.id == HOUSEHOLD_ID)
        ).first()
        if exists is None:
            connection.execute(insert(schema.household).values(id=HOUSEHOLD_ID, created_at=_now()))


class LiveRoles(Mapping[str, Role]):
    """Profile id -> role, reloaded when the database changed.

    `policy` decides synchronously: the roles stay in memory and are reloaded when
    SQLite's `PRAGMA data_version` says another connection wrote (another process: the
    `jarvis profile` commands). Other databases are read again at each decision.
    """

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._connection = engine.connect()
        self._version: int | None = None
        self._roles: dict[str, Role] = {}

    def invalidate(self) -> None:
        self._version = None

    def close(self) -> None:
        self._connection.close()

    def _fresh(self) -> dict[str, Role]:
        try:
            if self._engine.dialect.name == "sqlite":
                version = self._connection.exec_driver_sql("PRAGMA data_version").scalar()
                if version == self._version:
                    return self._roles
                self._version = cast(int, version)
            rows = self._connection.execute(
                select(schema.profile.c.id, schema.profile.c.role).where(
                    schema.profile.c.status == "active"
                )
            ).all()
            self._roles = {row.id: cast(Role, row.role) for row in rows}
            return self._roles
        finally:
            self._connection.rollback()  # end the read: the next one sees new commits

    def __getitem__(self, profile_id: str) -> Role:
        return self._fresh()[profile_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fresh())

    def __len__(self) -> int:
        return len(self._fresh())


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
    return name


def _role(role: str) -> None:
    if role not in get_args(Role):
        raise ProfileError(f"the role is one of {', '.join(get_args(Role))}")


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    """A row as JSON can hold it: a voiceprint's vector as its float32 numbers."""
    vector = row.get("vector")
    if isinstance(vector, bytes):
        import numpy as np

        row["vector"] = np.frombuffer(vector, dtype=np.float32).round(6).tolist()
    plain: dict[str, Any] = json.loads(json.dumps(row, default=str))
    return plain
