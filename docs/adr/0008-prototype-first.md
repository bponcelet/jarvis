# 0008. A usable single-process prototype before the full service split

- Status: Accepted
- Date: 2026-12-02

## Context

The fastest way to learn what works is to use Jarvis daily as early as possible.

## Decision

The first deliverable is a single command (`uv run jarvis`) on Windows with Ollama installed: push-to-talk, Whisper, LLM, Kokoro, three tools, simple memory, SQLite, a per-turn latency log and a "note that didn't work" command. It already uses the M0 contracts, so later milestones split it into services without rewriting it.

## Consequences

Failures noted during daily use become tickets. Alternatives are tried through configuration and kept only if the evaluation suites improve.
