# Jarvis

A local-first family voice assistant. It recognises each family member by voice, answers questions, plans the days, speaks up on its own when it is useful, and keeps everything that matters (voice, memory, profiles) at home.

Status: **starter package** — contracts, documentation and tooling are in place; the prototype is built from the tickets in `docs/tickets/`.

## Documentation

| Document | Content |
| --- | --- |
| [docs/technical-spec.md](docs/technical-spec.md) | Reference specification: architecture, stack, services, data model, permissions, memory and personality, proactivity, plugins, targets, tests, plan M0–M12, scope traceability (section 17) |
| [docs/functional-spec.md](docs/functional-spec.md) | What the family can do (F01–F35), hardware, hologram box variants, benchmark of similar projects |
| [docs/roadmap.md](docs/roadmap.md) | Milestones M0–M6 to V1 (Feb 15, 2027), then M7–M12 (V2, mobile app, face and box, dedicated server, V3, product), and the ticket index |
| [docs/tickets/](docs/tickets/) | Tickets with acceptance criteria: M0 foundations, usable prototype |
| [docs/adr/](docs/adr/) | Architecture decision records |
| [docs/getting-started-windows.md](docs/getting-started-windows.md) | Laptop setup: uv, Ollama, Docker Desktop, Claude Code, corporate proxy |
| [AGENTS.md](AGENTS.md) / [CLAUDE.md](CLAUDE.md) | Rules and workflow for coding agents |

## Quick start (Windows, PowerShell)

```powershell
git clone https://github.com/bponcelet/jarvis.git
cd jarvis
uv sync                       # Python 3.12 and dev dependencies
uv run pre-commit install     # ruff check and ruff format before each commit
uv run pytest                 # contracts and fakes
```

Optional infrastructure services (PostgreSQL, Valkey, SearXNG, Kiwix), with Docker Desktop running:

```powershell
scripts/fetch-kiwix.ps1           # once: Wikipedia sample for Kiwix
docker compose up -d --wait       # waits until all four are healthy
uv run pytest -m integration      # checks them
```

Coming with a later ticket:

```powershell
uv run jarvis check      # verifies prerequisites (ticket P-09)
```

`main` is protected: every change goes through a pull request with green CI (Ubuntu and Windows).

Audio on the laptop (microphone, push-to-talk, speaker) needs the `voice` extra:

```powershell
uv sync --extra voice        # sounddevice, pynput, faster-whisper, onnxruntime (several hundred MB)
uv run jarvis devices        # list microphones and speakers (--all: every host API)
uv run jarvis echo           # hold right Ctrl, speak, release: you hear yourself
uv sync --extra voice --extra cuda   # NVIDIA GPU only: adds cuBLAS for faster-whisper
uv run jarvis listen         # hold right Ctrl, speak (text appears live), release: timing
```

The LLM runs in Ollama (`ollama pull gemma4:26b`, chosen at milestone 1, ADR 0014):

```powershell
uv run jarvis ask "Quelle est la capitale de la Belgique ?"   # streamed answer and first-token time
```

Jarvis speaks with Kokoro; it needs the separate eSpeak NG program for phonemes (ADR 0011):

```powershell
winget install eSpeak-NG.eSpeak-NG
uv run jarvis check          # tests every prerequisite for real and says what is missing
uv run jarvis                # hold right Ctrl, ask, release: Jarvis answers aloud; press to interrupt
```

The tool-calling suite scores a model on French requests, without microphone or network ([evals/README.md](evals/README.md)):

```powershell
uv run jarvis eval tools                         # every case once; --repeat 3, --only weather, --model qwen3.6:27b
uv run jarvis eval compare before.json after.json
```

The household's profiles live in `data/household.sqlite3`, created and migrated at start-up (M3-01). Once voices are recognised (M3-04), a role changed here is used by a running Jarvis at its next decision:

```powershell
uv run jarvis profile add Camille --role parent    # roles: parent, adult, teen, child, guest; --lang en
uv run jarvis profile list
uv run jarvis profile role Camille adult
uv run jarvis profile export Camille               # everything about the person, in data/exports/
uv run jarvis profile erase Camille                # asks first; reports each store; also deletes the exports
```

A parent changes the permission table (technical spec, section 7) for a role or for one member, by category; a running Jarvis applies it to its next decision (M3-05):

```powershell
uv run jarvis permission set child lists denied     # levels: allowed, approval, denied
uv run jarvis permission set Camille home allowed   # one member: prevails over their role's cell
uv run jarvis permission list                       # the cells changed
uv run jarvis permission reset child lists          # back to the table's cell
```

A parent reads the action log: every decision and tool call, and every change made from the keyboard (M3-05):

```powershell
uv run jarvis log --today                           # what Jarvis did or was asked today
uv run jarvis log --name Camille                    # a member's lines, and the keyboard's about them
uv run jarvis log --name guest                      # the calls of voices no profile matched
```

"Stop everything" pauses Jarvis's own initiatives, across a restart, until a parent lifts the pause (M3-07):

```powershell
uv run jarvis resume                                # lift the pause from the keyboard
```

Parental approvals reach the parents on Telegram, through the household's own private bot (M3-08). To set it up once:

1. In Telegram, ask @BotFather for a new bot (`/newbot`) and copy its token.
2. Add the token to `.env` (never commit it): `JARVIS__TELEGRAM__TOKEN=<token>`.
3. Start Jarvis: it prints `Telegram: reading the household's bot (linking accounts, parents' approvals)`.

A parent then links each member's Telegram account. The code is valid for 5 minutes, and Jarvis must be running to read it:

```powershell
uv run jarvis telegram link Camille                 # shows the code to send as /link <code>
uv run jarvis telegram unlink Camille               # a lost phone: remove the member's accounts
```

No tool needs a parent's approval by default. To try it, set a category to approval for a role, for example `uv run jarvis permission set child lists approval`: a child's request then reaches every linked parent, restated, with "Autoriser" and "Refuser"; the first parent who answers decides, the other parents' messages say who did, and Jarvis tells the child the result. With no answer within 10 minutes, it is refused.

"Stop everything" (`control`) cannot be changed, and a ringing alarm's "stop" is never refused. Restart Jarvis after closing a category for everyone, or opening one for a member: what Jarvis says it can do is written at start-up.

Each member then records their voice once (M3-03), with Jarvis stopped: they read five sentences, and only their voiceprints are kept, never the audio. `profile list` shows whose voice is enrolled, and who must enrol again after a model change:

```powershell
uv run jarvis enrol Camille            # adds samples, keeping the 10 newest
uv run jarvis enrol Camille --reset    # starts over
```

Then the family session (M3-04) measures how well the voices are told apart. Jarvis must be stopped. Each named member says 20 everyday requests in turn, and `invité` adds a voice that is not enrolled. Only scores are kept. Use the report to choose `speaker_id.threshold`:

```powershell
uv run jarvis eval speakers --live Camille Alpha invité
uv run jarvis eval speakers --live Camille --turns 10
```

The wake-word session (M1-07) measures the wake word on your voice and microphone, with Jarvis stopped. You say each phrase twice, each as it is shown, then stay a few minutes without saying the name (talk, TV) to count false wakes. Only scores are kept. Use the report to choose `wake_word.threshold`:

```powershell
uv run jarvis eval wake --live
uv run jarvis eval wake --live --turns 10 --minutes 10
```

## Repository layout

```text
src/jarvis/
  shared/        contracts: engines.py, events.py, config.py, i18n.py
  backends/      hardware adapters (only place allowed to know CUDA, ROCm, Metal); fake.py for tests
  services/      gateway, voice_hub, fast_intents, orchestrator, policy, tool_hub, memory, scheduler, channel_telegram
  satellite/     satellite client (laptop now, Raspberry Pi later)
plugins/         one folder per MCP plugin with manifest.yaml
locales/         user-facing text per language
personality/     core.md, hand-written personality core
config/          dev-laptop.yaml, example.env
evals/           evaluation suites and results
tests/           mirrors src/
```

## Working with Claude Code

Open the folder in VS Code with the Claude Code extension, then run `/next-ticket`. Claude Code reads `CLAUDE.md`, plans the ticket, waits for approval, writes tests first, and opens a branch; Ben reviews and merges. `/review` checks a branch against the rules; `/eval` runs the evaluation suites.

## Principles

Local first · hardware-independent · every integration is a plugin · every action goes through `policy` · no audio on disk · English code, multilingual product. Details in [AGENTS.md](AGENTS.md) and [docs/adr/](docs/adr/).
