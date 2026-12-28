# Architecture Decision Records

Short records of decisions that shape the code. Each ADR is immutable once accepted; a later ADR can supersede it.

| ADR | Decision | Status |
| --- | --- | --- |
| [0001](0001-python-orchestrator.md) | Python for the server and orchestration | Accepted |
| [0002](0002-hardware-independence.md) | Hardware independence through four engine interfaces | Accepted |
| [0003](0003-local-first.md) | Local first: the brain stays home, tools may go out | Accepted |
| [0004](0004-mcp-plugins.md) | Every integration is an MCP plugin with a manifest | Accepted |
| [0005](0005-wake-word-and-tts-licensing.md) | Train our own wake word; Kokoro for speech synthesis | Accepted |
| [0006](0006-english-code-multilingual-product.md) | English for code and docs; multilingual product through locale files | Accepted |
| [0007](0007-agent-driven-development.md) | Coding agents write, Ben merges | Accepted |
| [0008](0008-prototype-first.md) | A usable single-process prototype before the full service split | Accepted |
| [0009](0009-incremental-transcription.md) | Incremental transcription while the person speaks | Accepted |
| [0010](0010-commit-on-agreement.md) | Commit transcribed text on agreement, not only at pauses (extends 0009) | Rejected |
| [0011](0011-espeak-as-a-separate-program.md) | Kokoro's phonemes from espeak-ng run as a separate program (resolves 0005's open question) | Accepted |
| [0012](0012-own-wake-word-from-the-start.md) | Our own wake word from the start, trained on synthetic voices (narrows 0005) | Accepted |
| [0013](0013-synthetic-voice-suite.md) | A voice suite of synthetic voices, generated in memory | Accepted |
| [0014](0014-gemma-4-as-the-main-model.md) | Gemma 4 26B A4B as the main model | Accepted |
| [0015](0015-no-pyav-in-the-jarvis-process.md) | No PyAV in the Jarvis process | Accepted |
| [0016](0016-echo-cancellation-with-livekit-apm.md) | Echo cancellation with LiveKit's WebRTC audio processing | Accepted |
| [0017](0017-abilities-come-from-plugin-manifests.md) | What Jarvis can do comes from the plugin manifests | Accepted |
| [0018](0018-plugins-own-their-state.md) | Plugins own their state and tell Jarvis about events through MCP (completes 0004) | Accepted |
| [0019](0019-sqlite-now-postgresql-later.md) | The household database: SQLite now, PostgreSQL later (amends 0008) | Accepted |
| [0020](0020-speaker-embeddings-from-wespeaker.md) | Speaker embeddings from WeSpeaker's ECAPA-TDNN, pretrained on VoxCeleb (amends 0009's speaker step) | Accepted |
| [0021](0021-telegram-in-process-over-httpx.md) | Telegram in the Jarvis process, over the raw Bot API with httpx | Accepted |
| [0022](0022-memory-facts-worded-as-orders-accepted-risk.md) | A memory fact worded as an order: an accepted risk until routines | Accepted |

Template for a new ADR:

```markdown
# NNNN. Title

- Status: Proposed | Accepted | Superseded by NNNN
- Date: YYYY-MM-DD

## Context
## Decision
## Consequences
```
