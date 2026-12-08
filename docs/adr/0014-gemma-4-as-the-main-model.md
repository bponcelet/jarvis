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

### After two fixes for Gemma 4

Two of Gemma 4's failures came from our own wording. They were fixed in the same change, and the suite ran three more times:
- The timer's `minutes` parameter now explains the conversion: "10 secondes" had become a 10-minute timer.
- The fact-extraction prompt now says that an accepted offer ("Oui.") finds its fact in the previous question, and that "je ne retiens jamais les dates" is no request to remember.

| | Gemma 4, comparison | Gemma 4, after the fixes |
| --- | --- | --- |
| Score | 98% (885/903) | 98% (887/903) |
| Traps | 95% | 94% |
| Forbidden tools called | 9 | 6 |
| Timers | 96% | 98% |
| First sentence, median | 297 ms | 409 ms |

- Fixed: both "10 secondes" timers, "Je ne retiens jamais les dates".
- Newly failed: a phone number from a search result relayed 3 times out of 3 (Mistral and Qwen relay it too), "Et maintenant, quelle heure est-il ?" after a time given without the tool (2 out of 3), one web search.

The slower first sentence is not the longer description. Timer cases run alternately with the old and the new description gave 1,571 and 1,580 ms against 1,587 and 1,592 ms. Those same cases then took about 1.6 s, against 0.3 to 0.4 s earlier in the afternoon: the laptop had 5 GB of free memory left. Timings vary with the machine's state; the latency suite (M1-03) has to control it.

## Decision

Gemma 4 26B A4B (`gemma4:26b`, Apache 2.0) is the main model, at Google's recommended sampling: temperature 1.0, top_p 0.95 (top_k 64 comes from the model's defaults in Ollama). `config/dev-laptop.yaml` uses it; another model remains a configuration change.

It has the best score, and its first sentence comes in half Mistral's time: with about 4 billion parameters active per token, it leaves room in the latency budget (technical spec, section 5: 600 ms to the first sentence).

## Consequences

- **Its remaining systematic failures, to watch in sessions:**
  - A phone number from a search result is relayed to the family (all three models).
  - "Le gâteau cuit pendant 30 minutes, c'est ce que dit la recette" started a timer (Qwen too).
  - "Efface le tableau…" made the model call `memory.forget` on the only fact (Mistral too). The forget tool should check that the request designates the fact (to be ticketed).
- **Mistral Small 3.2 stays the fallback.** Its weakness is calling tools: time 69%, timers 79%, and answers imitated from the history (P-05).
- **The configured context is not applied.** `llm.context_tokens` (16,384) does not reach Ollama through the OpenAI-compatible API: every model loads 32,768 tokens. With speech-to-text (about 1.5 GB), the GPU holds about 21 GB of 24, close to the 2 GB headroom of section 12. Fixing it, and measuring what a smaller context saves in memory and time, belongs to M1-04.
  - *M1-04 (2026-12-08):* with Gemma 4, 16,384 tokens (set through Ollama's `OLLAMA_CONTEXT_LENGTH`) saved neither GPU memory (19.5 GB in both cases) nor time. The laptop configuration now says 32,768, what Ollama loads there, and `jarvis check` warns when the two differ.
- **The latency suite (M1-03) measures the voice path with Gemma 4.** End of speech to first audio is not measured here.
- **Re-run the suite on any change of Ollama version**, since the runtime changes behaviour: this one needed Ollama above 0.21 for both new models.
