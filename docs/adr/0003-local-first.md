# 0003. Local first: the brain stays home, tools may go out

- Status: Accepted
- Date: 2026-12-02

## Context

Privacy is both a family requirement and the product's main selling point, yet a useful assistant needs external services (calendar, routing, weather, web search).

## Decision

Voice, transcription, model, memory and profiles never leave the local network. External plugins send only minimal technical requests, declared in their manifest. No audio is ever written to disk.

## Consequences

Every plugin must declare its egress; the console lists what leaves the house. Telegram in V1 is an accepted, disclosed exception (messages transit through Telegram's servers).
