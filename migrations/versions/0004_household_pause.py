"""The household's pause: "stop everything" pauses Jarvis's own initiatives until a parent
resumes them, across a restart (ticket M3-07).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-26
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("household") as batch:
        batch.add_column(sa.Column("paused_since", sa.String(32), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("household") as batch:
        batch.drop_column("paused_since")
