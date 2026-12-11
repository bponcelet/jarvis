"""The household database: profiles, voiceprints, permissions, action log, approvals,
channel links (ticket M3-01; technical spec, section 6).

Revision ID: 0001
Revises:
Create Date: 2026-12-11
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

ROLES = "('parent', 'adult', 'teen', 'child', 'guest')"


def upgrade() -> None:
    op.create_table(
        "household",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("created_at", sa.String(32), nullable=False),
    )
    op.create_table(
        "profile",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("household_id", sa.String(32), sa.ForeignKey("household.id"), nullable=False),
        sa.Column("name", sa.String(80), unique=True),
        sa.Column("role", sa.String(8), nullable=False),
        sa.Column("lang", sa.String(8), nullable=False),
        sa.Column("status", sa.String(8), nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.CheckConstraint(f"role IN {ROLES}", name="ck_profile_role"),
        sa.CheckConstraint("status IN ('active', 'erased')", name="ck_profile_status"),
    )
    op.create_table(
        "voiceprint",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "profile_id",
            sa.String(32),
            sa.ForeignKey("profile.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("vector", sa.LargeBinary, nullable=False),
        sa.Column("dimension", sa.Integer, nullable=False),
        sa.Column("duration_s", sa.Float, nullable=False),
        sa.Column("quality", sa.Float, nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
    )
    op.create_table(
        "permission",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("role", sa.String(8)),
        sa.Column("profile_id", sa.String(32), sa.ForeignKey("profile.id", ondelete="CASCADE")),
        sa.Column("category", sa.String(32), nullable=False),
        sa.Column("level", sa.String(8), nullable=False),
        sa.CheckConstraint("(role IS NULL) <> (profile_id IS NULL)", name="ck_permission_target"),
        sa.CheckConstraint(
            "level IN ('allowed', 'approval', 'denied')", name="ck_permission_level"
        ),
        sa.UniqueConstraint("role", "profile_id", "category", name="uq_permission"),
    )
    op.create_table(
        "action_log",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("at", sa.String(32), nullable=False),
        sa.Column("profile_id", sa.String(32)),
        sa.Column("tool", sa.String(64), nullable=False),
        sa.Column("arguments", sa.Text, nullable=False),
        sa.Column("decision", sa.String(24), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("summary", sa.Text, nullable=False),
    )
    op.create_index("ix_action_log_profile", "action_log", ["profile_id"])
    op.create_index("ix_action_log_at", "action_log", ["at"])
    op.create_table(
        "approval",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "action_log_id",
            sa.String(32),
            sa.ForeignKey("action_log.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("requested_by", sa.String(32)),
        sa.Column("answered_by", sa.String(32)),
        sa.Column("status", sa.String(8), nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.Column("answered_at", sa.String(32)),
        sa.CheckConstraint(
            "status IN ('pending', 'allowed', 'denied', 'expired')", name="ck_approval_status"
        ),
    )
    op.create_table(
        "channel_link",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "profile_id",
            sa.String(32),
            sa.ForeignKey("profile.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("channel", sa.String(16), nullable=False),
        sa.Column("external_id", sa.String(64), nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.UniqueConstraint("channel", "external_id", name="uq_channel_link"),
    )


def downgrade() -> None:
    for table in (
        "channel_link",
        "approval",
        "action_log",
        "permission",
        "voiceprint",
        "profile",
        "household",
    ):
        op.drop_table(table)
