# 0001. Python for the server and orchestration

- Status: Accepted
- Date: 2026-12-02

## Context

The voice and AI ecosystem (Whisper, Kokoro, speaker embeddings, wake-word training, MCP SDK, LLM clients) is Python-first. Heavy computation runs in native engines (llama.cpp, Ollama, CTranslate2, ONNX Runtime), so Python's speed is not the bottleneck. Coding agents are very effective in Python.

## Decision

The server is Python 3.12 with asyncio, FastAPI and Pydantic, managed with uv.

## Consequences

Fast iteration and access to the whole ecosystem. Latency-critical or embedded parts (satellite audio, the box) may later be rewritten in Rust; since services talk through APIs and the event bus, a component can be replaced without touching the rest.
