# 0007. Coding agents write, Ben merges

- Status: Accepted
- Date: 2026-12-02

## Context

Most of the code will be written by coding agents (Claude Code) under Ben's supervision, to reach a usable V1 quickly.

## Decision

Contracts are fixed first (M0). Each task is a ticket with acceptance criteria and tests written first. One agent per service, on its own branch. CI must pass. No agent merges into `main`; Ben reviews and merges, reading `policy`, secrets, authentication and external-content handling line by line.

## Consequences

Rules for agents live in `AGENTS.md` and `CLAUDE.md`. Parallel work is possible from M2 onwards.
