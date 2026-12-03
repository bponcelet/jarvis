# M0 — Foundations

Goal: fix the contracts and the tooling so that agents can work in parallel safely. Ben drives this milestone closely ([ADR 0007](../adr/0007-agent-driven-development.md)).

Each ticket: write the tests first, keep the PR small, CI green, Ben merges.

---

## M0-01 — Repository bootstrap

**Goal**: the starter package becomes a working repository.

**Scope**
- `git init`, first commit of the starter package, `main` protected (no direct push).
- `uv sync` installs the `dev` group; `uv run pytest` and `uv run ruff check` pass.
- Pre-commit hooks for ruff format and ruff check.

**Acceptance criteria**
- [x] `uv run pytest` passes on Windows and in CI.
- [x] `uv run ruff check .` and `uv run ruff format --check .` pass.
- [x] README quick start works from a fresh clone.

---

## M0-02 — Engine interfaces

**Goal**: freeze the four hardware-independent interfaces ([ADR 0002](../adr/0002-hardware-independence.md)).

**Scope**
- Review and complete `src/jarvis/shared/engines.py`: `LLMClient`, `Transcriber`, `Synthesizer`, `SpeakerEncoder`.
- Streaming signatures: LLM tokens and synthesized audio chunks are async iterators.
- Fake implementations in `src/jarvis/backends/fake.py` for tests.

**Acceptance criteria**
- [x] Each interface has a docstring stating inputs, outputs, units (sample rate, dtype) and error behaviour.
- [x] Fakes satisfy the protocols (checked by a test with `isinstance` on `runtime_checkable` protocols).
- [x] No vendor-specific import anywhere in `shared/`.

---

## M0-03 — Event schemas

**Goal**: freeze the messages exchanged between services.

**Scope**
- Review and complete `src/jarvis/shared/events.py`: `Utterance`, `AssistantReply`, `ToolCall`, `ToolResult`, `ProactiveCandidate`, `ActionDecision`.
- Every event carries `lang` and an id; timestamps are UTC.

**Acceptance criteria**
- [x] JSON round-trip tests for every event, including the `utterance` example from technical spec section 4.
- [x] JSON Schemas exported to `docs/schemas/` by a script, checked in CI.

---

## M0-04 — Configuration

**Goal**: one typed configuration, loaded from `config/*.yaml` plus environment variables.

**Scope**
- `src/jarvis/shared/config.py` with Pydantic Settings; `hardware`, `languages`, `assistant_name`, `llm`, `stt`, `tts`, `speaker_id`, `quiet_hours`.
- `JARVIS_CONFIG` selects the file; env vars override (`JARVIS__LLM__MODEL=...`).

**Acceptance criteria**
- [x] `config/dev-laptop.yaml` loads and validates.
- [x] An invalid value (unknown `hardware`) fails at startup with a clear message.

---

## M0-05 — Locale files

**Goal**: no hard-coded user-facing text from day one ([ADR 0006](../adr/0006-english-code-multilingual-product.md)).

**Scope**
- `src/jarvis/shared/i18n.py`: `t(key, lang, **params)` reading `locales/<lang>/messages.yaml`, falling back to the household's first language.
- French messages for the prototype.

**Acceptance criteria**
- [x] Missing key raises in tests, logs a warning in production.
- [x] A test fails if a string literal is passed to the TTS from business code (simple AST check is enough).

---

## M0-06 — Infrastructure services

**Goal**: supporting services start with one command.

**Scope**
- `compose.yaml` with `postgres` (pgvector), `valkey`, `searxng`, `kiwix`; profiles for `cuda`, `rocm`, `vulkan`, `cpu` reserved for later server images.
- Health checks; volumes; local-network binding only.

**Acceptance criteria**
- [x] `docker compose up -d` brings all four services to healthy on Docker Desktop for Windows.
- [x] SearXNG answers a JSON search on `localhost`.

---

## M0-07 — CI

**Goal**: every PR is checked automatically.

**Scope**
- GitHub Actions on Ubuntu, CPU only: `uv sync`, ruff, pytest, license check of dependencies, `pip-audit` (or equivalent) for vulnerabilities.
- License check fails on non-commercial or unknown licenses unless listed in `docs/license-allowlist.md`.

**Acceptance criteria**
- [x] CI runs on every PR and blocks merge when red.
- [x] A deliberately added non-commercial dependency makes CI fail.
