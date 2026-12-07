# 0012. Our own wake word from the start, trained on synthetic voices

- Status: Accepted
- Date: 2026-12-07

## Context

[ADR 0005](0005-wake-word-and-tts-licensing.md) allowed openWakeWord's pre-trained models (CC BY-NC-SA 4.0) for local development, never shipped. AGENTS.md is stricter: no dependency, model or dataset under a non-commercial license. When planning M1, Ben chose to follow AGENTS.md: a non-commercial model in development would shape thresholds, tests and habits that the product could not keep.

Training needs many spoken examples of the name. Recording the family is not possible at this stage (AGENTS.md rule 4: no audio on disk), and the product must train any name a family chooses (technical spec, section 5).

## Decision

- No pre-trained wake-word model is used, even in development. This narrows ADR 0005, which otherwise stands.
- From M1, the wake word is our own model, trained on synthetic voices: positive examples of the name synthesized with Kokoro's voices (several voices, speeds and background noises), negative examples from datasets whose license allows commercial use.
- Training computes the audio features in memory and stores only those features, never audio files: synthetic voices hold no family voice, but rule 4 stays simple to check.
- Every dataset and model used for training is listed with its license in `docs/license-allowlist.md`.

## Consequences

- M1-07 builds the training pipeline before Jarvis can be woken by voice; the push-to-talk key and the voice end-of-speech (M1-06) are used until then.
- Kokoro has one French voice; most positive examples come from its other voices. Whether synthetic voices generalise to the family's voices is measured in M1-07 with Ben's voice, live, without recording.
- The same pipeline later trains the name a family chooses (M12).
