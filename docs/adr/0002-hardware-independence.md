# 0002. Hardware independence through four engine interfaces

- Status: Accepted
- Date: 2026-12-02

## Context

Development happens on an RTX 5090 laptop under Windows, but the dedicated server may be an AMD mini-PC, a Mac or a CPU-only machine.

## Decision

Business code only talks to `LLMClient`, `Transcriber`, `Synthesizer` and `SpeakerEncoder` (see `src/jarvis/shared/engines.py`). Only adapters in `src/jarvis/backends/` know the hardware. Hardware is chosen in configuration (`hardware: nvidia-cuda | amd-rocm | vulkan | apple-metal | cpu`) with auto-detection and CPU fallback. Portable model formats: GGUF (LLM, whisper.cpp) and ONNX (Kokoro, speaker embedding).

## Consequences

No CUDA call outside adapters. CI runs on CPU only. A hardware target is declared supported only after passing the latency and tool-calling suites.

## Follow-up

- 2026-12-08 (M1-06): the set of interfaces grows with the engines Jarvis needs, on the same rule. `VoiceActivityDetector` (Silero VAD, ONNX on the CPU) ends utterances; `WakeWordDetector` (M1-07) says whether the name was just said, from our own model over Google's speech embedding (ONNX on the CPU).
- 2026-12-10 (M2-01): `Embedder` turns texts into vectors, to choose the tools of a turn (multilingual-e5-small, ONNX on the CPU); memory may use it in M5.
