# CLAUDE.md

Guidance for Claude Code in this repository. The shared rules for all coding agents are in AGENTS.md and apply in full:

@AGENTS.md

## Where things are

- `docs/technical-spec.md` — reference specification (architecture, contracts, data model, targets). Read the relevant section before any task.
- `docs/functional-spec.md` — what the family should be able to do (F01–F35).
- `docs/roadmap.md` and `docs/tickets/` — milestones and tickets with acceptance criteria.
- `docs/adr/` — architecture decisions; do not contradict them without proposing a new ADR.
- `src/jarvis/shared/` — contracts: `engines.py` (hardware-independent interfaces), `events.py` (messages between services), `config.py`, `i18n.py`.

## Working style for this repo

- Ben supervises architecture and features; you implement. When a ticket is ambiguous or conflicts with the spec, ask before coding.
- Plan first for anything touching more than one service: list files to change and the tests you will add, then wait for approval.
- Prefer configuration over code for trying alternatives (model, voice, thresholds): the improvement loop depends on it.
- Latency matters: when touching the voice path, run the latency measurement and report the numbers in the PR.
- Ben develops on Windows (PowerShell). Give commands that work there; avoid bash-only syntax in docs and scripts, or provide both.
- Hardware is an RTX 5090 laptop today, but never assume CUDA outside `backends/`.

## Useful slash commands

- `/next-ticket` — pick the next ticket from the roadmap and plan it.
- `/review` — review the current branch against AGENTS.md and the spec.
- `/eval` — run the evaluation suites and summarise the results.

For a second opinion on architecture or licensing, use the `architecture-reviewer` subagent.
