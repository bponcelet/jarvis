# 0013. A voice suite of synthetic voices, generated in memory

- Status: Accepted
- Date: 2026-12-07

## Context

The technical specification (section 13) plans a voice suite of utterances recorded by each family member, replayed whenever an audio model changes. AGENTS.md rule 4 forbids audio on disk, tests included. Ben chose, when planning M1, to keep rule 4 as it is.

## Decision

- The voice suite and the latency suite (M1-03) synthesize their utterances with Kokoro at run time, in memory, and feed them to the transcriber as if spoken. No audio file is written or committed.
- The voices, speeds and added noises are part of the suite's definition, so runs stay comparable.
- How Jarvis understands the family's real voices is measured live, in sessions: the turn log and the trial log keep the text and the timings, never the audio.

## Consequences

- Synthetic voices are cleaner than real ones: the suite catches regressions, not the real accuracy for the family, which sessions measure.
- Recording the family for evaluation would need a new ADR, with their consent, a storage limit and an exception to rule 4.
- Section 13 of the technical specification is updated accordingly.
