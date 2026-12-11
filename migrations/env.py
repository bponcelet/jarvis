"""Alembic's environment for the household database (ticket M3-01).

Migrations run from Jarvis (`jarvis.services.household.database.migrate`), which hands
over an open connection; never from the `alembic` command line, which would need the
database URL, a secret, in a file.
"""

from __future__ import annotations

from alembic import context

connection = context.config.attributes.get("connection")
if connection is None:
    raise RuntimeError("run migrations through Jarvis: jarvis.services.household.database")
# Batch mode: SQLite alters a table by copying it.
context.configure(connection=connection, target_metadata=None, render_as_batch=True)
with context.begin_transaction():
    context.run_migrations()
