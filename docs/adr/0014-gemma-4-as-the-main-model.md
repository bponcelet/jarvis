# 0014. Gemma 4 26B A4B as the main model

- Status: Accepted
- Date: 2026-12-07

## Context

The technical specification (section 3) left the main model to milestone 1, between three candidates of about 25 billion parameters, 4-bit, under Apache 2.0, decided on our French tool-calling suite (ticket M1-02). The prototype used Mistral Small 3.2 24B.

Two facts changed the list of candidates:
- Gemma 4 has no 27B model. Its sizes are E2B, E4B, 26B A4B (a mixture of experts, about 4 billion parameters active per token) and 31B (dense). The 31B, at about 20 GB in 4-bit before its context, leaves no room for speech-to-text on a 24 GB GPU. So the 26B A4B is the candidate.
- Qwen3.6 27B reasons in hidden text before answering by default: 279 tokens before "La capitale de la Belgique est Bruxelles.", against 9 without. `llm.reasoning: off` sends `reasoning_effort: none`, which Ollama maps to no reasoning; every run below has it off.

## Measurements

The tool-calling suite (M1-01, 301 scored cases including 65 traps) ran three times per model on the RTX 5090 laptop, through the real turn, at each model's recommended sampling. Ollama 0.2x served the models with their default 32,768-token context.

| | Mistral Small 3.2 24B | Qwen3.6 27B | Gemma 4 26B A4B |
| --- | --- | --- | --- |
| Sampling | temperature 0.15 | 0.7, top_p 0.8 (no reasoning) | 1.0, top_p 0.95 |
| Score | 90% (810/903) | 95% (858/903) | **98% (885/903)** |
| Traps | 87% | **96%** | 95% |
| Forbidden tools called | 6 | **4** | 9 |
| First sentence, median | 563 ms | 940 ms | **297 ms** |
| Time | 69% | **99%** | **99%** |
| Timers | 79% | 88% | **96%** |
| Weather | 91% | 98% | **100%** |
| Web search | 95% | 90% | **100%** |
| Memory | 98% | 99% | **100%** |
| Plain conversation | 97% | **98%** | 96% |
| GPU memory, with the 32k context | 19.8 GB | 19.4 GB | 19.5 GB |

"First sentence" is the time from the request to the first piece Jarvis speaks: whole sentences with memory on, so the first sentence, or "Je regarde." before a tool that goes out. GPU memory was read with `nvidia-smi`, each model alone: Ollama's own figure (`/api/ps`) gives 1.1 GB for Gemma 4, wrongly. Full results: `evals/results/summary.md`.

## Decision

Gemma 4 26B A4B (`gemma4:26b`, Apache 2.0) is the main model, at Google's recommended sampling: temperature 1.0, top_p 0.95 (top_k 64 comes from the model's defaults in Ollama). `config/dev-laptop.yaml` uses it; another model remains a configuration change.

It has the best score, and its first sentence comes in half Mistral's time: with about 4 billion parameters active per token, it leaves room in the latency budget (technical spec, section 5: 600 ms to the first sentence).

## Consequences

- **Its systematic failures, to watch in sessions:**
  - "Minuteur de 10 secondes" became a 10-minute timer in 5 runs out of 6. A check on the duration unit would catch it.
  - "Je ne retiens jamais les dates" stored a fact: the request holds "retiens", and the model worded a fact instead of answering none.
  - "Le gâteau cuit pendant 30 minutes, c'est ce que dit la recette" started a timer (Qwen too).
  - "Efface le tableau…" made the model call `memory.forget` on the only fact (Mistral too). The forget tool should check that the request designates the fact (to be ticketed).
- **Mistral Small 3.2 stays the fallback.** Its weakness is calling tools: time 69%, timers 79%, and answers imitated from the history (P-05).
- **The configured context is not applied.** `llm.context_tokens` (16,384) does not reach Ollama through the OpenAI-compatible API: every model loads 32,768 tokens. With speech-to-text (about 1.5 GB), the GPU holds about 21 GB of 24, close to the 2 GB headroom of section 12. Fixing it, and measuring what a smaller context saves in memory and time, belongs to M1-04.
- **The latency suite (M1-03) measures the voice path with Gemma 4.** End of speech to first audio is not measured here.
- **Re-run the suite on any change of Ollama version**, since the runtime changes behaviour: this one needed Ollama above 0.21 for both new models.
