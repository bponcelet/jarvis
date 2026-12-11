# 0019. The household database: SQLite now, PostgreSQL later (amends 0008)

- Status: Accepted
- Date: 2026-12-11

## Context

M3 needs a household database: profiles, voiceprints, permissions, the action log, approvals and channel links (technical spec, section 6). The spec planned PostgreSQL with pgvector. ADR 0008 kept the prototype on SQLite, as one command on the laptop with no service to run.

## Decision

The household database starts as one SQLite file, `data/household.sqlite3`, through SQLAlchemy 2 and Alembic. Moving to PostgreSQL (with pgvector, in M5) is a change of `database.url` and a data copy, not a rewrite. Ben chose this over PostgreSQL in Docker from M3.

- **The memory exception.** The memory keeps its own `data/memory.sqlite3` and schema until M5 moves it, with its vectors, to PostgreSQL ([ADR 0018](0018-plugins-own-their-state.md)). Plugins keep their own files, as before.
- **Connection string.** `database.url` is a secret (a PostgreSQL URL can carry a password): never logged; only a SQLite file's path is shown.
- **Safety.** SQLite runs in WAL mode with `synchronous=NORMAL`, so a log line does not wait for the disk, and with `secure_delete`, so an erased row is overwritten. At start-up Jarvis backs the file up with SQLite's backup API, then applies pending migrations in one transaction (DDL included). A failed migration is named and its backup kept, and never overwritten by a later start; a successful run deletes the backup, so no erased profile lingers in it.
- **Ids.** Opaque and prefixed (`prf_` + ULID for a profile), never a name.

## Consequences

- One file to back up with `data/`, and no service to install before M5.
- Nothing may rely on a SQLite-only feature without a fallback. `PRAGMA data_version`, which lets a running Jarvis see a role changed by another process, falls back to reading the roles again at each decision on another engine.
- On PostgreSQL, `policy` would read the roles synchronously over the network at each decision, inside the event loop. M5 must keep them in memory and refresh them on a notification (`LISTEN`/`NOTIFY`) instead.
- Writes come from one Jarvis process and short keyboard commands; SQLite's single writer is enough until channels and the console (M4, M6) add writers, which M5's move answers.
