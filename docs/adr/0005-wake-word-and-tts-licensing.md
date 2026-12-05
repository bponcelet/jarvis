# 0005. Train our own wake word; Kokoro for speech synthesis

- Status: Accepted
- Date: 2026-12-02

## Context

openWakeWord's pre-trained models are licensed CC BY-NC-SA 4.0 (non-commercial). Piper moved to GPL-3.0. Jarvis is meant to become a product.

## Decision

We train our own wake-word models (the training pipeline is part of the product, which also enables user-chosen assistant names). Pre-trained openWakeWord models may be used for local development only and are never shipped. Speech synthesis uses Kokoro (Apache 2.0); Piper may only run as a separate, unmodified service if ever needed (e.g. for Dutch).

## Consequences

A license check runs in CI. Dutch needs another local voice to be evaluated.

## Open question (2026-12-03): Kokoro's phonemizer is GPL

**Resolved on 2026-12-05 by [ADR 0011](0011-espeak-as-a-separate-program.md):** espeak-ng runs as a separate, unmodified program, and `kokoro-onnx`, `phonemizer` and `espeakng-loader` were removed.

The first CI license check (M0-07) found that the Kokoro model is Apache-2.0 but `kokoro-onnx` phonemizes text in-process with `phonemizer` (GPL-3.0-or-later) and `espeakng-loader`, whose wheels bundle the espeak-ng library (GPL-3.0). That is the same constraint that ruled out Piper: GPL code may only run as a separate, unmodified service.

Both packages are temporary exceptions in `docs/license-allowlist.md` (development only). P-04 must resolve this before anything ships, either by running speech synthesis as a separate service (as for Piper), or by using a non-GPL grapheme-to-phoneme step for French; the choice is recorded as a new ADR.
