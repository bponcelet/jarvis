"""The household database's tables (technical spec, section 6; ticket M3-01).

The migrations in `migrations/versions/` create these tables; a test checks that both
agree. Timestamps are UTC ISO 8601 strings, so the file reads the same under SQLite and
PostgreSQL. Ids are opaque and prefixed (`prf_` + ULID): never a name.
"""

from __future__ import annotations

from sqlalchemy import (
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

ROLES = ("parent", "adult", "teen", "child", "guest")
LEVELS = ("allowed", "approval", "denied")

metadata = MetaData()

household = Table(
    "household",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("created_at", String(32), nullable=False),
    # Since when "stop everything" paused Jarvis's own initiatives; None: not paused (M3-07).
    Column("paused_since", String(32)),
)

profile = Table(
    "profile",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("household_id", String(32), ForeignKey("household.id"), nullable=False),
    # None once erased: the row stays as a tombstone while plugins still hold data under
    # its id (M3-01, until M3-06 erases them).
    Column("name", String(80), unique=True),
    Column("role", String(8), nullable=False),
    Column("lang", String(8), nullable=False),
    Column("status", String(8), nullable=False),
    Column("created_at", String(32), nullable=False),
    CheckConstraint(f"role IN {ROLES}", name="ck_profile_role"),
    CheckConstraint("status IN ('active', 'erased')", name="ck_profile_status"),
)

voiceprint = Table(
    "voiceprint",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("profile_id", String(32), ForeignKey("profile.id", ondelete="CASCADE"), nullable=False),
    Column("vector", LargeBinary, nullable=False),  # float32, never audio
    Column("dimension", Integer, nullable=False),
    Column("duration_s", Float, nullable=False),
    Column("quality", Float, nullable=False),
    Column("created_at", String(32), nullable=False),
    # The encoder's model id (ONNX sha256 and front-end version, ADR 0020): voiceprints
    # of another model are never compared. "" for rows from before M3-03.
    Column("model", String(128), nullable=False, server_default=""),
)

permission = Table(
    "permission",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("role", String(8)),
    Column("profile_id", String(32), ForeignKey("profile.id", ondelete="CASCADE")),
    Column("category", String(32), nullable=False),
    Column("level", String(8), nullable=False),
    CheckConstraint("(role IS NULL) <> (profile_id IS NULL)", name="ck_permission_target"),
    CheckConstraint(f"level IN {LEVELS}", name="ck_permission_level"),
    UniqueConstraint("role", "profile_id", "category", name="uq_permission"),
)

action_log = Table(
    "action_log",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("at", String(32), nullable=False),
    # No foreign key: the keyboard (M3-05) and guests log too.
    Column("profile_id", String(32)),
    Column("tool", String(64), nullable=False),
    Column("arguments", Text, nullable=False),  # JSON, long text cut (M3-05)
    Column("decision", String(24), nullable=False),
    Column("status", String(16), nullable=False),
    Column("summary", Text, nullable=False),
    Index("ix_action_log_profile", "profile_id"),
    Index("ix_action_log_at", "at"),
    # `decided`, `running`, `done`, `unverified`, `failed`, `interrupted` (M3-05).
    Index("ix_action_log_status", "status"),
)

approval = Table(
    "approval",
    metadata,
    Column("id", String(32), primary_key=True),
    Column(
        "action_log_id",
        String(32),
        ForeignKey("action_log.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("requested_by", String(32)),  # the profile the action is for
    Column("answered_by", String(32)),  # the parent who answered; "erased" once erased
    Column("status", String(8), nullable=False),
    Column("created_at", String(32), nullable=False),
    Column("answered_at", String(32)),
    CheckConstraint(
        "status IN ('pending', 'allowed', 'denied', 'expired')", name="ck_approval_status"
    ),
)

channel_link = Table(
    "channel_link",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("profile_id", String(32), ForeignKey("profile.id", ondelete="CASCADE"), nullable=False),
    Column("channel", String(16), nullable=False),
    Column("external_id", String(64), nullable=False),
    Column("created_at", String(32), nullable=False),
    UniqueConstraint("channel", "external_id", name="uq_channel_link"),
)

# A pending link (M3-08, ADR 0021): one code per profile, unique among those waiting;
# `wrong` counts the wrong codes tried while it waited, so 10 in all void it, even
# across a restart.
link_code = Table(
    "link_code",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("profile_id", String(32), ForeignKey("profile.id", ondelete="CASCADE"), nullable=False),
    Column("code", String(6), nullable=False),
    Column("expires_at", String(32), nullable=False),
    Column("wrong", Integer, nullable=False),
    Column("created_at", String(32), nullable=False),
    UniqueConstraint("profile_id", name="uq_link_code_profile"),
    UniqueConstraint("code", name="uq_link_code_code"),
)
