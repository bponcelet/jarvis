"""The action log's lines by status: at each start, the `running` ones are found without
reading a year of lines (ticket M3-05).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-23
"""

from __future__ import annotations

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_action_log_status", "action_log", ["status"])


def downgrade() -> None:
    op.drop_index("ix_action_log_status", "action_log")
