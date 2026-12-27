"""Pending Telegram links: the 6-digit code `jarvis telegram link` shows, until it is
used or expires (ticket M3-08, ADR 0021).

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "link_code",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column(
            "profile_id",
            sa.String(32),
            sa.ForeignKey("profile.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("code", sa.String(6), nullable=False),
        sa.Column("expires_at", sa.String(32), nullable=False),
        sa.Column("wrong", sa.Integer, nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.UniqueConstraint("profile_id", name="uq_link_code_profile"),
        sa.UniqueConstraint("code", name="uq_link_code_code"),
    )


def downgrade() -> None:
    op.drop_table("link_code")
