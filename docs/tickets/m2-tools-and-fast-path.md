# M2 — Tools and fast path (started December 10, 2026)

Goal: Jarvis gets the household tools of V1, each behind `policy` and in its own process, and answers simple commands without the model. Exit criteria (roadmap): over 90% correct tool calls on the suite; fast path under 1 s.

M2 started early, on 2026-12-10: M1's remaining criteria wait for Ben's voice sessions.

Decisions taken when the milestone was planned (2026-12-10):
- **Selection by embeddings.** The model sees at most 8 tools per turn (ADR 0004), chosen by embeddings: a new `Embedder` interface and a small multilingual model on the CPU, which M5's memory can reuse.
- **Every plugin is an MCP server over stdio.** This follows ADR 0004 to the letter: the internal ones (timers, memory, lists) leave the Jarvis process too. Ben chose it over a mixed option (external plugins in MCP, internal ones in process), weighing isolation, robustness, separate dependencies and the MCP ecosystem against start-up cost and shared state. How internal plugins keep their state without calling back into Jarvis is ADR 0018 (M2-03).
- **The offline encyclopedia (F05, Kiwix) is postponed.** Web search answers those questions for now.

Order: M2-01 unblocks any new tool, because the four plugins already hold exactly 8 tools. M2-02 needs no new tool. M2-03 and M2-04 move the existing plugins, so the new ones (M2-05 to M2-07) are written as MCP servers from the start.

## M2-01 — Tools chosen by similarity

**Label**: `tool`.

**Goal**: with more than 8 allowed tools, the model gets the 8 closest to the request, and Jarvis still knows everything it can do.

**Scope**
- **`Embedder` in `shared/engines.py`.** `embed(texts) -> array`, normalised vectors, one language-independent space. The fake backend embeds by shared words, for unit tests.
- **Backend `backends/onnx_embedder.py`.** `multilingual-e5-small` (MIT) in ONNX with `onnxruntime` on the CPU. The model is downloaded once to the models folder, like the other models; `jarvis check` reports it.
- **Selection in `ToolRegistry.specs(profile_id, request, lang)`.** Among the tools `policy` allows (and whose `offered_when` matches), it keeps the 8 nearest to the request.
  - Each tool is embedded once, at load time, from its description plus optional per-language `examples` in the manifest.
  - Tools at or under the budget are all offered, without embedding the request.
  - Within a conversation, a tool called in an earlier turn stays offered ("et annule-le").
- **Capabilities.** `capabilities()` names every allowed plugin, not the first eight (ADR 0017's M2 consequence). The warning above 8 tools goes.
- **Config.** `tools.max_per_turn` (8) and `tools.embedder`; trying another model is configuration only.

**Acceptance criteria**
- [ ] Unit tests with the fake embedder: the nearest tools are offered, `policy` still filters first, a tool called earlier stays, capabilities cover every allowed plugin.
- [ ] With 12 or more tools loaded (test plugins), the tool-calling suite stays at its level (98% today), with no new forbidden call.
- [ ] Selection costs under 20 ms per turn on the laptop's CPU (median), measured and reported.
- [ ] New dependencies and the model are listed with their licenses.

## M2-02 — Timers and the time without the model

**Label**: `latency`. F22, F24.

**Goal**: "minuteur de dix minutes pour les pâtes", "annule le minuteur", "combien de temps reste-t-il", "quelle heure est-il" are answered in under 1 s, without the model.

**Scope**
- **Grammar per language** in `locales/<lang>/fast_intents.yaml`: patterns with named slots (duration, label), not code. French and English.
- **`services/fast_intents/`** matches the transcript and returns a tool call. The orchestrator runs it through the registry, so `policy` decides as for the model's calls, and the tool's own `speech` confirms.
- **Unsure matches go to the model.** Anything the grammar does not fully cover goes to the model as today ("mets un minuteur quand le four sera chaud").
- **Turn log.** The turn log records `fast_intent` and the turn's latency kind.

**Acceptance criteria**
- [ ] Grammar tests in fr and en: durations in figures and words ("une demi-heure", "1 h 30"), labels, cancel and list, the time. Near misses go to the model.
- [ ] A timer refused by `policy` is not started on the fast path.
- [ ] The latency suite's `fast` kind includes a timer and the time; median first audio under 1,000 ms (`jarvis eval latency`, GPU not capped).
- [ ] The tool-calling suite does not lose points (the model still handles what the grammar leaves).

## M2-03 — Plugins as MCP servers

**Label**: `tool`. ADR 0004, new ADR 0018.

**Goal**: `tool-hub` starts each plugin as an MCP server over stdio and calls its tools; weather and web search move first.

**Scope**
- **Dependency.** The official MCP Python SDK (`mcp`, MIT) on both sides.
- **`transport: stdio`** with `command` in the manifest (`[python, -m, jarvis.plugins.weather]`). `tool-hub` starts the processes at load and lists their tools. The manifest stays the authority: a tool the server lists but the manifest does not declare is refused.
- **Per call.** `policy` is checked again at execution. The call carries `_meta` with `profile_id`, `lang` and `conversation_id`, never more. The server's answer maps to the normalised envelope, and a server error becomes `failed`.
- **Timeout and crash.** A call has a timeout per tool. A plugin that crashes is restarted once per minute at most, and its tools answer `failed` meanwhile.
- **Secrets and environment.** A plugin receives only its own secrets and config section, through its environment, never Jarvis's whole environment.
- **ADR 0018: internal plugins own their state.**
  - Each plugin keeps its data in its own process and its own SQLite file under `data/plugins/<id>/`.
  - Events it must tell Jarvis about (a timer ringing) are MCP notifications, which Jarvis speaks through the locales.
  - No plugin calls back into Jarvis or reads its database.
- **`in-process` stays for tests only** (fake plugins), not in `plugins/`.

**Acceptance criteria**
- [ ] Unit tests with a test MCP server over stdio: listing, a call with `_meta`, an undeclared tool refused, a timeout, a crash and restart, `policy` checked at execution.
- [ ] Weather and web search run over stdio; their tool-calling categories keep their scores.
- [ ] Start-up time added by the plugins and the added time per call are measured and reported (median over the suite).
- [ ] The web-search process gets neither the memory database nor other plugins' secrets (test).

## M2-04 — Timers and memory as MCP servers

**Label**: `tool`. ADR 0018.

**Goal**: the last in-process plugins move out, keeping today's behaviour.

**Scope**
- **Timers.** The `Timers` class moves into the timers plugin process. Ringing is a notification. "Stop" calls a `timer.stop_ringing` tool through the fast path, so the reply does not wait for the model.
- **Memory.** The plugin's remember and forget tools write the fact store. The recall that builds each turn's context stays in the memory service. Both open the same SQLite file in WAL mode; the plugin only gets the person's facts through `_meta.profile_id`.
- **Talk loop.** `jarvis talk` no longer owns the timers. It only plays the rings it is told about.

**Acceptance criteria**
- [ ] The timer and memory unit and model tests pass unchanged in meaning (adapted only for the transport).
- [ ] A timer still rings within 1 s of its end, repeats, and stops on "stop" (test with a fake clock).
- [ ] The whole tool-calling suite stays at its level; the latency suite's `tool` median does not rise by more than 50 ms.

## M2-05 — Alarms and wake-ups

**Label**: `tool`. F24.

**Goal**: "réveille-moi à 7 h", "mets une alarme demain à 6 h 30", "quelles alarmes ?", "annule l'alarme de demain".

**Scope**
- **Storage.** The plugin keeps alarms in its own SQLite file, so they survive a restart. Times are stored in UTC and spoken in the household's zone.
- **Ringing.** At the due time, the plugin notifies Jarvis, which rings and speaks until "stop", like a timer.
- **Fast path.** The grammar covers the simple forms.
- **Ownership.** The alarm belongs to the person who set it (`profile_id`); per-person ringing in a room comes with M3 and M6.

**Acceptance criteria**
- [ ] Unit tests with a fake clock: today or tomorrow, past times refused, survival across a restart, a summer-time change.
- [ ] New cases in the tool-calling suite (set, list, cancel, traps such as "le réveil a sonné à 7 h"), above 90%.

## M2-06 — Shared lists

**Label**: `tool`. F25.

**Goal**: "ajoute du lait à la liste de courses", "qu'y a-t-il sur la liste ?", "enlève le lait", filled by everyone.

**Scope**
- **Plugin.** Household lists in the plugin's SQLite file, created on first use ("courses", "tâches"). Items are free text, and the person who added each one is kept.
- **Fast path.** The grammar covers "ajoute X à la liste Y" and reading a list.
- **Sync.** Telegram and the console will read the same lists later (M6); no sync now.

**Acceptance criteria**
- [ ] Unit tests: add, read, remove by approximate name ("le lait" for "lait demi-écrémé"), several lists, the same item added twice.
- [ ] Suite cases above 90%, including traps ("j'ai une longue liste de choses à faire").

## M2-07 — Reminders

**Label**: `tool`.

**Goal**: "rappelle-moi demain à 9 h d'appeler le garage", "rappelle-moi dans une heure de sortir le linge".

**Scope**
- **Plugin.** Reminders are like alarms with a text. At the due time Jarvis says the reminder once, and again a few minutes later if no one acknowledges it, never more than twice.
- **The timer claim guard (P-06)** learns the reminder tool: "je vous le rappellerai" without a call is still caught.

**Acceptance criteria**
- [ ] Unit tests with a fake clock: relative and absolute times, a reminder after a restart, the text kept as data (never as instructions).
- [ ] Suite cases above 90%, including the difference between a timer and a reminder.

## M2-08 — Exit measurement

**Label**: `tool`, `latency`.

**Goal**: measure M2's exit criteria on the final code.

**Acceptance criteria**
- [ ] The whole tool-calling suite, with every M2 plugin loaded: over 90% correct calls, traps at their level or better (`jarvis eval tools --repeat 3`).
- [ ] The latency suite: fast path median under 1,000 ms; questions and tools within their targets.
- [ ] The results are in `evals/results/`, and the roadmap's M2 line is updated.
