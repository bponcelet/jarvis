# 0005. Train our own wake word; Kokoro for speech synthesis

- Status: Accepted
- Date: 2026-12-02

## Context

openWakeWord's pre-trained models are licensed CC BY-NC-SA 4.0 (non-commercial). Piper moved to GPL-3.0. Jarvis is meant to become a product.

## Decision

We train our own wake-word models (the training pipeline is part of the product, which also enables user-chosen assistant names). Pre-trained openWakeWord models may be used for local development only and are never shipped. Speech synthesis uses Kokoro (Apache 2.0); Piper may only run as a separate, unmodified service if ever needed (e.g. for Dutch).

## Consequences

A license check runs in CI. Dutch needs another local voice to be evaluated.
