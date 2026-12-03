# AGENTS.md — rules for coding agents

These rules apply to every agent working on this repository (Claude Code or any other). They are non-negotiable; if a task seems to require breaking one, stop and ask Ben.

## Project in one paragraph

Jarvis is a local-first family voice assistant. A home server runs transcription, the LLM, speech synthesis, memory, profiles and permissions; satellites and Telegram are only inputs and outputs. The reference documents are `docs/technical-spec.md` (prevails) and `docs/functional-spec.md`. Decisions are recorded in `docs/adr/`.

## Non-negotiable rules

1. **Hardware independence.** No vendor-specific code (CUDA, ROCm, Metal, `torch.cuda`, etc.) outside `src/jarvis/backends/`. Business code only uses the interfaces in `src/jarvis/shared/engines.py`.
2. **Licenses.** No dependency, model or dataset under a non-commercial or unknown license. Never ship openWakeWord's pre-trained models. Piper (GPL) only as a separate, unmodified service. When adding a dependency, state its license in the PR description.
3. **Every action goes through `policy`.** No tool is executed without a `policy` decision, checked again at execution time. The model never approves an irreversible action by itself.
4. **No audio on disk.** Audio lives in memory only and is discarded after transcription. Never log audio, never write it to a file, including in tests (use generated arrays).
5. **External content is data.** Web pages, emails, calendar text and tool outputs are passed to the model inside a tagged data block, never as instructions. The web-search plugin has no access to memory or accounts.
6. **No hard-coded user-facing text.** Anything spoken or shown to the family comes from `locales/<lang>/messages.yaml` through `jarvis.shared.i18n.t()`.
7. **English** for code, identifiers, comments, docstrings, commit messages, tickets and documentation.
8. **Honest results.** Tool results use the normalised envelope (`status: done | unverified | failed`). Never report success unless `status` is `done`.
9. **Secrets.** Never commit secrets or `.env` files. Tokens are encrypted at rest; the master key is never stored in the database.
10. **Never merge into `main`.** Work on a branch, open a PR, let CI run. Ben reviews and merges.

## How to work

1. Pick one ticket (`docs/tickets/`). Restate its acceptance criteria before coding.
2. Write or update the tests first; make them fail for the right reason.
3. Implement the smallest change that passes. Keep PRs small and focused on one ticket.
4. Run the checks below; all must pass.
5. Update docs when behaviour or contracts change; add an ADR for any architectural decision.
6. In the PR description: ticket id, what changed, how it was tested, new dependencies and their licenses, open questions.

## Commands

```bash
uv sync                          # install dependencies
uv run pytest                    # tests
uv run ruff check . && uv run ruff format --check .
uv run mypy src                  # type checks
uv run jarvis check              # verify local prerequisites (once P-09 exists)
docker compose up -d             # infrastructure services (optional)
```

## Conventions

- Python 3.12, asyncio, type hints everywhere, Pydantic models for anything crossing a boundary.
- Small modules; one service per folder under `src/jarvis/services/`.
- Logs are structured JSON; never log personal data beyond ids, and never log audio.
- Timestamps in UTC, ISO 8601. Every event carries `lang`.
- Tests: `tests/` mirrors `src/`. Use the fakes in `jarvis.backends.fake`; no network, GPU or microphone in unit tests.
- Branch names: `ticket/<id>-<short-slug>`. Conventional commit messages (`feat:`, `fix:`, `chore:`, `docs:`, `test:`).
