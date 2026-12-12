"""Voiceprints record the model that made them (ticket M3-03, ADR 0020).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Rows from before have no known model: "" is never compared, so their owners enrol again.
    with op.batch_alter_table("voiceprint") as batch:
        batch.add_column(sa.Column("model", sa.String(128), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("voiceprint") as batch:
        batch.drop_column("model")
