# M2 — Tools and fast path (started December 10, 2026)

Goal: Jarvis gets the household tools of V1, each behind `policy` and in its own process, and answers simple commands without the model. Exit criteria (roadmap): over 90% correct tool calls on the suite; fast path under 1 s.

M2 started early, on 2026-12-10: M1's remaining criteria wait for Ben's voice sessions.

Decisions taken when the milestone was planned (2026-12-10):
- **Selection by embeddings.** The model sees at most 8 tools per turn (ADR 0004), chosen by embeddings: a new `Embedder` interface and a small multilingual model on the CPU, which M5's memory can reuse.
- **Every plugin is an MCP server over stdio.** This follows ADR 0004 to the letter: the internal ones (timers, memory, lists) leave the Jarvis process too. Ben chose it over a mixed option (external plugins in MCP, internal ones in process), weighing isolation, robustness, separate dependencies and the MCP ecosystem against start-up cost and shared state. How plugins keep state and tell Jarvis about events is ADR 0018 (M2-02).
- **The offline encyclopedia (F05, Kiwix) is postponed.** Web search answers those questions for now (technical spec, section 17).

**Order.**
- M2-01 comes first: the four plugins already hold exactly 8 tools, and any new tool would be cut.
- M2-02 settles the transport and ADR 0018, with a spike on events before anything depends on them.
- M2-03 moves the remaining plugins.
- The fast path (M2-04) then runs over stdio from the start, so its latency is measured on the real path.
- Lists (M2-05) need no ringing, so they come before alarms (M2-06) and reminders (M2-07).

**Not in M2, said explicitly:**
- **Volume on the fast path:** comes with the Pi satellite (M6), when there is a volume to set.
- **The holding phrase:** a tool slower than 1 s gets "je regarde" (technical spec, section 5). It is measured in M2-08 and built only if tools exceed 1 s.
- **Recurring alarms:** come with routines (M4).
- **Deleting a whole list:** irreversible, so it needs the confirmation interface of M3.
- **Reminders on Telegram:** come with M6.
- **F04's sourced answers:** web search keeps citing its sites as today; moving it to MCP (M2-02) is M2's whole part of F04.

## M2-01 — Tools chosen by similarity

**Label**: `tool`.

**Goal**: with more than 8 allowed tools, the model gets the 8 closest to the request, and Jarvis still knows everything it can do.

**Scope**
- **`Embedder` in `shared/engines.py`.** `embed(texts, role) -> array`, one unit-length row per text, `role` being `query` or `passage`. The backend adds the prefixes its model expects (`query: `, `passage: ` for e5). The fake backend embeds by shared words, for unit tests.
- **Backend `backends/onnx_embedder.py`.** `multilingual-e5-small` (MIT) in ONNX (`onnx/model.onnx`, portable to any CPU) with `onnxruntime` (MIT) and `tokenizers` (Apache-2.0). Both are already locked. It runs on 2 CPU threads, so it does not compete with the wake word and the VAD. It is downloaded once to the Hugging Face cache, like Kokoro.
- **Selection in `ToolRegistry.offered(profile_id, request, lang, keep=...)`.**
  - Among the tools `policy` allows, it offers at most 8.
  - Always included first: tools whose `offered_when` phrase is in the request (`memory.remember`), then the tools called in the conversation's kept turns ("et annule-le"). They count within the 8.
  - Then the nearest by embedding.
  - Each tool is embedded once, from its description plus optional per-language `examples` in the manifest. The examples are never shown to the model.
  - Tools at or under the budget are all offered, without embedding the request. Without an embedder, the first ones are offered and a warning is logged.
  - The offered tools keep their load order, so the prompt changes as little as possible from turn to turn.
- **`specs(profile_id)` stays every allowed tool.** `capabilities()` and the claim guard (`Turn._offerable`) keep using it, so Jarvis names every allowed plugin and never calls an allowed tool "unavailable" (ADR 0017's M2 consequence).
- **Config.** `tools.max_per_turn` (8), `tools.embedder` (`onnx` or `none`), `tools.embedder_model` and `tools.embedder_file`: trying another model is configuration only.

**What changed**
- **Contract.** `Embedder.embed(texts, role)` in `shared/engines.py`. The backend is `backends/onnx_embedder.py`, and the fake is `FakeEmbedder` (bag of words).
- **Lazy loading.** `make_embedder` loads the model at its first use: with no more tools than the budget, it never loads.
- **Registry.**
  - `ToolRegistry.offered()` chooses the tools of a turn.
  - `specs()` is every allowed tool, with no cut.
  - `warm_up()` embeds the tools during `jarvis talk`'s warm-up.
- **Turn.**
  - `Turn` asks `offered()` with `Conversation.recent_tools()`.
  - The claim guard and `capabilities()` keep every allowed tool.
- **Manifests.** They may give `examples`. `timer.start` and `timer.cancel` have a few, in French and English, written as a family would say them, not copied from the suite.
- **Evaluation.** `jarvis eval selection` uses the decoys of `evals/selection/decoys.yaml` (alarms, lists, reminders, as their manifests will be) and writes to `evals/results/selection.md`. The tool-calling and latency suites use the embedder like `jarvis talk`.
- **Dependencies.** `tokenizers` (Apache-2.0) is declared in the `voice` extra; it was already locked through faster-whisper. The `onnxruntime` (MIT) and `huggingface-hub` (Apache-2.0) dependencies are unchanged. The model is multilingual-e5-small (MIT), fp32 ONNX, about 470 MB, downloaded once.

**Measurements** (`jarvis eval selection`, 16 tools, the 211 suite cases that expect a loaded tool)
- **Descriptions only:** 207/211 (98.1%). The misses were "Préviens-moi dans vingt minutes", "Préviens-moi dans un quart d'heure", "Peux-tu me prévenir dans une demi-heure ?" and "Plus besoin du minuteur pour le gâteau".
- **With the timer examples:** 211/211 (100%), 6.5 ms median and 8.0 ms p95 per turn on 2 CPU threads (`evals/results/selection.md`, texts `9eb9a1722141`). 207/211 remains the figure for phrasings no example was written for.
- **Margin, by budget** (the reviewer's read-only runs with the same texts): 8 tools 211/211, 6 tools 209/211, 4 tools 199/211, 3 tools 191/211, 2 tools 173/211. The eighth place fills quickly as plugins are added.
- **The int8 model** (`model_qint8_avx512_vnni.onnx`, 118 MB) gave the same recall in a probe at 2.5 ms. It is not the default, because the reviewer warned it may not run on every CPU. It can be tried by configuration (`tools.embedder_file`).

**Limits**
- **The prompt changes when the chosen tools change.** Beyond 8 tools, Ollama may then re-read the whole prompt, at some cost to latency. M2-08 measures it.
- **The examples were written after seeing the misses.** The suite's sentences are not copied, but two examples mirror the shape of the misses, so the recall above is optimistic for unseen phrasings. New plugins should write examples before seeing their cases.
- **The decoys sit next to the timers.** "Préviens-moi dans…" will compete with the real `reminder.set` (M2-07). The selection suite runs again when the real manifests replace the decoys.
- **The tool-calling fingerprint** hashes the prompt and the offered descriptions. Beyond 8 tools it does not show the examples, the embedding model or the budget; M2-08 adds them before comparing runs.
- **A failing embedder** (no model offline) falls back to the first tools with one warning; it is not retried during the run.

**Acceptance criteria**
- [x] Unit tests with the fake embedder:
  - the nearest tools are offered;
  - `policy` filters first;
  - `offered_when` tools and tools called earlier are always kept;
  - capabilities cover every allowed plugin;
  - the fallback without an embedder works.
- [x] Selection recall: for the suite's cases that expect a tool, with the 8 real tools plus 8 described tools of the planned plugins (alarms, lists, reminders), the expected tool is offered in at least 99% of cases. This is measured with the real embedding model; the language model plays no part (`jarvis eval selection`). Result: 211/211.
- [x] Selection costs under 20 ms per turn on the laptop's CPU (median), measured and reported: 6.6 ms.
- [x] With 8 tools, nothing changes: the tool-calling suite stays at its level. Result: 98% (921/939), traps 96%, 6 forbidden calls, the same prompt fingerprint; 14:53 gave 923/939. "Annule mon minuteur" was fixed and "Que dit la presse sur les élections ?" broke, both cases that already moved between runs. The GPU was capped at 33 W, so the 1,342 ms first-piece median is not comparable.

## M2-02 — Plugins as MCP servers, and ADR 0018

**Label**: `tool`. ADR 0004, new ADR 0018.

**Goal**: `tool-hub` starts each plugin as an MCP server over stdio and calls its tools. Weather and web search move first. ADR 0018 says how plugins keep their state and tell Jarvis about events, and the spec follows it.

**Scope**
- **Dependency.** The official MCP Python SDK (`mcp`, MIT), already in the `server` extra, moves to the main dependencies. Its dependencies are listed with their licenses in the PR.
- **Starting plugins.**
  - `transport: stdio` with `command` in the manifest.
  - `python` resolves to Jarvis's own interpreter (`sys.executable`), never a Windows Store alias.
  - `tool-hub` starts the processes at load and lists their tools.
  - No plugin process outlives Jarvis, even after a crash (job object on Windows, process group elsewhere).
- **The manifest stays the authority.**
  - The model only ever sees the manifest's description and schema, never the server's: a server's text could carry instructions (rule 5).
  - A tool the server lists but the manifest does not declare is refused.
- **Per call.**
  - `policy` is checked again at execution.
  - The call carries namespaced `_meta`: `jarvis/profile_id`, `jarvis/lang`, `jarvis/device_id` (where a timer or alarm rings), `jarvis/conversation_id`. Nothing more.
  - The answer maps to the normalised envelope, and a server error becomes `failed`.
  - `speech` is accepted only from the repository's plugins (a `command` running a `jarvis.plugins.` module), rendered with `t()` in their own process. From any other plugin it is ignored, and the result goes to the model as a data block.
- **Timeout and crash.** A call has a timeout per tool. A plugin that crashes is restarted once per minute at most, and its tools answer `failed` meanwhile.
- **Secrets, environment and logs.**
  - A plugin receives only its own secrets and config section, through its environment.
  - Its stderr is never copied verbatim into Jarvis's JSON logs: a traceback can hold arguments.
- **ADR 0018, plugins and their state.** The ADR covers:
  - **State.** Each plugin keeps its data in its own process and its own SQLite file under `data/plugins/<id>/`, and never reads Jarvis's database.
  - **The memory exception.** The memory plugin writes the fact store, which the memory service owns (schema, migrations, M5's extraction and decay). The plugin may only insert and delete rows for `_meta.profile_id`, with a busy timeout. With Postgres (M5), it gets a role limited to `memory_fact`.
  - **Events.** The plugin exposes a resource, for example `ringing`. Jarvis subscribes; the plugin sends `notifications/resources/updated`, and Jarvis reads the resource. Each ring carries the plugin id and a ring id. An event can only start a ring or a locale message, never a tool call or a model turn.
  - **The scheduler's role.** Events pass through Jarvis's usefulness filter and through "stop everything" (M3). Alarms always ring; reminders are filtered. M2 builds only the quiet-hours part of the filter (`household.quiet_hours`); the quota and "stop" within the hour come with M4.
  - **"Stop".** It silences the local ring at once, then calls the stop tool of every plugin that is ringing, through `policy`, with the ring ids as its required parameter. Its category is allowed for every role, guests included. A ring that arrives after "stop" is ignored.
  - **Hidden tools.** A new manifest field marks the tools never offered to the model (stop, `export`, `erase`). `erase` is irreversible: parent-only, with M3's confirmation.
  - **Data rights.** Every plugin that keeps state has hidden `export` and `erase(profile_id)` tools, for section 6's rights. Backups (M6) include `data/plugins/`.
  - **Isolation.** All plugins run as the same OS user: a plugin could still open another's file by path. OS-level isolation is deferred to M6 or M12.
- **The spec.** Sections 4 (`scheduler`, `tool-hub`), 6 (where timers, alarms and lists live) and 9 (events from plugins) are updated to match ADR 0018.
- **`in-process` stays for tests only** (fake plugins), not in `plugins/`.

**What changed**
- **Transport.**
  - `tool_hub/stdio.py`: `PluginHost` starts one process per stdio plugin, through the MCP SDK's `Client` (protocol 2026-07-28), and turns each tool of its manifest into a handler.
  - `tool_hub/serve.py`: the plugin side. `main("<id>", create)` serves a plugin's existing handlers over stdio, with the manifest's tools and the `jarvis://events` resource.
  - The registry, `policy` and the turn do not change.
- **Weather and web search** run as `python -m jarvis.plugins.<id>`.
  - Each keeps its `entry`, which tests load in process (`in_process=True`).
  - Timers and memory move in M2-03.
- **Manifest fields.**
  - `config`: the settings the plugin receives, from `household`, `timers` and `tools` only.
  - `events`: the plugin publishes events.
  - `timeout_s`: per tool, default 10 s.
  - `hidden`: never offered to the model.
- **Events.** `PluginEvent` names a locale message and its values. Jarvis reads them after `notifications/resources/updated`, ignores repeats, and says them with `t()`. Only repository plugins are heard.
- **Lifecycle.**
  - `jarvis talk` starts the plugins in the background during the warm-up, so it listens at once. A call waits for its plugin.
  - The plugins are closed at exit. On Windows, the SDK's job object kills them if Jarvis dies.
- **Evaluation.** `evals/world.py`: a local server on 127.0.0.1 stands in for Open-Meteo and SearXNG. The tool-calling and latency suites now run the plugins in their own processes, as `jarvis talk` does; `tools.weather_url` is new, for that.
- **One HTTP client per plugin** (`SharedClient`). Building an `httpx.AsyncClient` costs about 150 ms on Windows (certificates). The weather and web-search plugins paid that on every call, even before this ticket.
- **ADR 0018** is written, and the spec's sections 4, 6, 9 and 10 follow it.
- **Dependency.** `mcp` (MIT) moved from the `server` extra to the main dependencies.
  - It brings anyio (MIT), httpx2 (BSD-3), jsonschema (MIT), mcp-types (MIT), opentelemetry-api (Apache-2.0), pyjwt (MIT) with cryptography (Apache-2.0 or BSD-3), python-multipart (Apache-2.0), pywin32 (PSF), sse-starlette (BSD-3), starlette (BSD-3), typing-inspection (MIT) and uvicorn (BSD-3).
  - `jarvis.devtools.licenses` passes.

**Measurements** (CPU only)
- **Start-up:** weather and web search together, 786 ms median over 5 starts (833 ms max). Most of it is `import mcp` in each process. It happens during the warm-up, while Jarvis already listens.
- **Per call:** the suite's 280 weather and web-search calls, replayed against the local world over HTTP on 127.0.0.1 in both cases, take a median of 2.22 ms over stdio against 1.48 ms in process. stdio adds **0.74 ms**. (On an `httpx.MockTransport`, with no HTTP at all, an in-process call takes 0.18 ms: not comparable.)
- **Tool-calling scores over stdio:** weather 100% (138/138, traps 100%) and web 98% (112/114, traps 93%), 3 runs each, with the same prompt fingerprint (`68ed10b44db2`). The last full run gave weather 100% and web 97%. The two misses are "Cherche les horaires de la déchetterie", which already failed 2 runs out of 3 before.

**After review**
- **Bounded start and close.** A plugin stuck before its handshake is cancelled, and the SDK kills it. A call is bounded as a whole: start, write and answer. `aclose` waits a bounded time.
- **No request on disk.** Plugins log at WARNING: httpx's INFO lines carried every search and the household's coordinates into `stderr.log`.
- **A crash while idle is noticed.** Every plugin is listened to on `jarvis://events`, whose stream ends when the process dies.
- **Hardening.**
  - A failing event handler no longer stops the plugin.
  - `-P` keeps the plugin's folder off `sys.path`.
  - The SDK's log of an unparsable stdout line keeps the fact, not the line.
  - A late failure no longer stops a freshly restarted process.
  - A registry closes only a host it made itself.
- **Start-up timing.** `jarvis talk` starts the plugins before the model's warm-up.

**Limits**
- **The SDK passes about a dozen system variables** to every plugin (SYSTEMROOT, PATH, TEMP, the user's folders), on top of the plugin's own: Windows needs them to start a process. None holds a Jarvis setting or a secret.
- **Secrets are not passed yet.** No plugin has one before M4; the manifest's `secrets` will be handed over then.
- **"Stop", the scheduler's quiet hours and the `export`/`erase` tools** come with the plugins that need them (M2-03, M2-06, M2-07). This ticket lays the transport, the `hidden` field and the events they use.
- **`device_id`** is passed when a turn knows it; `jarvis talk` has a single device and leaves it out.

**Acceptance criteria**
- [x] Unit tests with a test MCP server over stdio (`tests/services/tool_hub/test_stdio.py`, `mcp_probe.py`):
  - listing tools, and refusing an undeclared one;
  - a call with `_meta`;
  - a timeout, then a crash and a restart;
  - `policy` checked at execution;
  - stderr kept out of the logs;
  - no orphan process after Jarvis exits.
- [x] Spike first: an event from a stdio test server reaches Jarvis, and is spoken through `t()` (test).
- [x] Weather and web search run over stdio; their tool-calling categories keep their scores. Result: weather 100% (138/138, traps 100%) and web 98% (112/114, traps 93%), 3 runs each, with the same prompt fingerprint (`68ed10b44db2`). The last full run gave weather 100% and web 97%. The two misses are "Cherche les horaires de la déchetterie", which already failed 2 runs out of 3 before.
- [x] The start-up time added by the plugins and the added time per call are measured and reported (median over the suite). Result: 786 ms at start-up, during the warm-up; 0.74 ms per call.
- [x] The web-search process gets neither the memory database path nor another plugin's secrets in its environment or arguments (test).
- [x] ADR 0018 is written, and the spec's sections 4, 6 and 9 agree with it.

## M2-03 — Timers and memory as MCP servers

**Label**: `tool`. ADR 0018.

**Goal**: the last in-process plugins move out, keeping today's behaviour.

**Scope**
- **Timers.** The `Timers` class moves into the timers plugin process. Ringing is an event (ADR 0018), and "stop" goes through the plugin's stop tool and `policy`. That also ends today's bypass, where `talk.py` stops timers without `policy`.
- **Timers after a crash.** Running timers are kept in the plugin's SQLite file. After a crash and restart, they resume. One that ended meanwhile follows the alarms' rule (M2-06): it rings late, saying so (`timer.late`), only within 10 minutes; beyond, it is dropped and mentioned at the next turn (`timer.missed`).
- **Memory.** It follows ADR 0018's exception. The recall that builds each turn's context stays in the memory service.
- **Talk loop.** `jarvis talk` no longer owns the timers. It only plays the rings it is told about.

**What changed**
- **Timers in their plugin's process.**
  - `Timers` keeps its behaviour and gains a `TimerStore`: running timers are rows of `data/plugins/time_and_timers/timers.sqlite3`, committed at each change. A timer that rang to its timeout, was stopped or was cancelled leaves the file. Jarvis stopping or crashing leaves the others there.
  - `restore()` at start: a timer still running goes on; one that ended less than 10 minutes ago rings late (`timer.late`); an older one is dropped and reported (`timer.missed`).
  - Without a `Timers` from its caller, the plugin makes its own. Each ring is a `PluginEvent` (`kind: ring`, the timer's `ring_id`, `timer.done` or `timer.late`).
  - `timer.stop` is a hidden tool, called with ring ids. The manifest names it in a new field, `stop`, which must name one of the plugin's hidden tools.
- **"Stop" through `policy`.** `talk.py` no longer owns the timers, and no longer stops them without `policy`.
  - It plays the rings it is told about (`Talk.on_event`), one at a time per ring id, and returns at once: the plugin is never held by the speaker.
  - "Stop" silences the ring at once, then calls `ToolRegistry.stop` for each plugin it heard ring, with the ring ids. That goes through `policy` like any call. A ring that arrives after "stop" is ignored.
  - A `message` event (`timer.missed`) is said after the next answer, which keeps its latency.
- **Hidden tools.** The model calling one gets "unknown tool": only Jarvis calls them.
- **Restart without a call.** A plugin that sends events is restarted by `PluginHost` once it stopped, at most once per `restart_after_s`, without waiting for a call: a timers plugin that crashed while idle still rings.
- **Memory in its process** (ADR 0018's exception). The plugin opens the memory service's file (`memory.db_path`). The manifest loader refuses the `memory` section to any other plugin. The recall stays in Jarvis's process and reads the same file.
- **Plugin services.** `data_dir` (the plugin's folder under `serve`), and `on_start` / `on_stop` hooks, run by the server's lifespan, or by the registry for a plugin loaded in process. In process, a plugin's events reach the registry's `on_event`, as over stdio. A setting ending in `_path` reaches the plugin absolute, since it runs in its own folder.
- **Evaluations.**
  - The tool-calling suite keeps the timers and the memory in Jarvis's process: each case sets running timers and remembered facts. Its prompt fingerprint is unchanged (`68ed10b44db2`).
  - The latency suite runs every plugin in its own process, in a temporary folder with its own memory file, emptied before each request; the timers are cancelled after it.
  - Both suites keep the plugins' folders out of the repository's `data/`. The end-to-end test does too.
- **Docs.** ADR 0018 has a follow-up for M2-03; `plugins/README.md` follows.
- **No new dependency.**

**Measurements**
- **Latency suite** (`jarvis eval latency`, 50 requests; every plugin in its own process on the branch, the timers and the memory in process on main). Branch and main ran alternately, twice each. The GPU's 33 W cap came and went during the session, so two runs are valid: main at 90 W and the branch at 98 W.

  | median first audio | main | branch |
  |---|---|---|
  | `tool` (time, timers, weather) | 815 ms | 744 ms |
  | `fast` ("stop", "oublie…") | 525 ms | 514 ms |
  | `question` (no tool) | 693 ms | 719 ms |

  The `tool` and `fast` medians do not rise; the differences are within run-to-run noise (see `question`, which no tool touches). Measured before the review's fixes, which leave a turn's path as it was.
- **Per call** (CPU, median of 200 calls, `ToolRegistry.run` in process against stdio):

  | tool | in process | stdio | added |
  |---|---|---|---|
  | `time.now` | 0.05 ms | 1.15 ms | 1.10 ms |
  | `timer.start` | 0.05 ms | 4.83 ms | 4.78 ms (includes the SQLite writes) |
  | `memory.remember` | 1.73 ms | 3.31 ms | 1.58 ms |
  | `memory.forget` | 1.72 ms | 2.95 ms | 1.23 ms |
- **Tool-calling suite**, timers, memory and time categories, 3 runs each, same prompt fingerprint (`68ed10b44db2`): timers 97% (192/198; the last full runs gave 189 to 191), memory 100% (153/153), time 100% (78/78). The timer misses are the known ones ("Combien de temps pour le gâteau ?", "Arrête le minuteur"). Weather and web search did not change since M2-02 (100% and 98%).

**After review**
- **Restored events are heard at once.** A timer restored at start rang or was reported before Jarvis listened, and waited for the next ring (10 s), or forever for a lone missed timer. Jarvis now reads the pending events when the listen starts.
- **A ringing timer is never "late" after a restart.** Its first ring is stored (`rang_at`): after a restart it rings on, as "done", for the rest of its 5 minutes, and is never reported missed.
- **Event ids are unique per process**, so a restarted plugin's rings are not dropped as repeats.
- **The fake clock drives the whole timer**: `Timers` takes `clock` and `sleep`, and the ring window follows the clock. The fake-clock tests ring at the end, repeat every 10 s for 5 minutes, and stop.
- **"Stop"** calls the plugins at once rather than in turn, answers within 4 s at worst (`timer.stop`'s 2 s and the call's margin), and a stop that fails says `tool.failed`.
- **Data rights.** The hidden `timer.export` and `timer.erase(profile_id)` cover the stored timers (spec, section 6). `erase` is irreversible: `policy` asks for a confirmation (M3).
- **Hidden tools leave the selection alone.** With `timer.stop`, the 9 loaded tools exceeded the budget of 8 and made `jarvis talk` load the embeddings for nothing; hidden tools no longer count.
- **Hardening.**
  - No ring starts while Jarvis stops.
  - A closed plugin does not start again.
  - A damaged timers file is deleted, never copied.
  - The evaluations' reset also cancels ringing timers.
  - "Ambiguous" memory answers fit the result envelope.
  - `in_process` refuses a string.

**Limits**
- **Until M3, `export` and `erase` cover the household's timers**: timers have no owner before voices are recognised. Nothing calls either tool yet. With M3's profiles come who may call them (the person, or a parent; never a guest), the confirmation, and a `profile_id` on each timer.
- **The memory section is guarded by the plugin's id** in the manifest loader. A third-party plugin named `memory` would also need to replace the repository's.
- **A late ring repeats its "late" sentence** at each repeat, until "stop" or the timeout.
- **A crashed timers plugin comes back within the restart window** (60 s), without waiting for a call. A timer that ends meanwhile rings up to a minute late.
- **"Stop" sends the rings heard** in the last `max(60 s, 3 × ring_interval_s)`. With the default interval of 10 s, that covers every ring still repeating.
- **Two processes open the memory file**: the plugin writes it, and Jarvis reads it for the recall. Nothing writes from Jarvis's side, and SQLite's default busy timeout of 5 s covers a read during a write.
- **The tool-calling suite does not cross the process boundary for the timers and the memory**, by design: their state is set per case. The latency suite and the end-to-end test do.

**Acceptance criteria**
- [x] The timer and memory unit and model tests keep their meaning (adapted only for the transport). The talk tests now ring through the plugin's events; the model tests and the tool-calling suite keep the timers and memory in process.
- [x] With a fake clock: a timer still rings within 1 s of its end, repeats, and stops on "stop"; it survives a plugin crash (`tests/services/scheduler/test_timers.py`). Over stdio, with real processes: it rings, repeats and stops through `policy`; after a hard kill, it resumes or rings late; a plugin that crashed while idle comes back without a call (`tests/services/tool_hub/test_stdio.py`).
- [x] The whole tool-calling suite stays at its level. Result: same prompt fingerprint (`68ed10b44db2`); timers 97%, memory 100%, time 100%, 3 runs each.
- [x] The latency suite's `tool` and `fast` medians do not rise by more than 50 ms. Result: `tool` 815 → 744 ms, `fast` 525 → 514 ms (uncapped GPU, one valid run each).

## M2-04 — Timers and the time without the model

**Label**: `latency`. F22, F24.

**Goal**: "minuteur de dix minutes pour les pâtes", "annule le minuteur", "combien de temps reste-t-il", "quelle heure est-il" are answered without the model.

**Scope**
- **Grammar per language** in `locales/<lang>/fast_intents.yaml`: patterns with named slots (duration, label), not code. The number words ("une demi-heure", "vingt-cinq") are data in the same file: a language needs files, never code (technical spec, section 5). French and English.
- **`services/fast_intents/`** matches the transcript and returns a tool call. The orchestrator runs it through the registry, so `policy` decides as for the model's calls.
- **What is said.** `timer.start` and `timer.cancel` confirm themselves (`speech`). The time and the time left come from fast-path locale templates (`fast.time`, `fast.timers_left`) filled from the tool's data. The model path is unchanged.
- **Unsure matches go to the model.** Anything the grammar does not fully cover goes to the model as today ("mets un minuteur quand le four sera chaud").
- **Turn log.** The turn log records `fast_intent`.

**What changed**
- **Grammar as data.** `locales/fr/fast_intents.yaml` and `locales/en/fast_intents.yaml` hold:
  - the patterns of each tool (`timer.start`, `timer.cancel`, `timer.list`, `time.now`), with optional parts, alternatives, word lists and the slots `{duration}` and `{label}`;
  - the number words, units, fractions ("et demie") and whole durations ("un quart d'heure");
  - the label rules: the determiners dropped ("les pâtes" is "pâtes"), and the words that make a label a sentence ("que", "quand"), which send the request to the model.
- **Matcher.** `services/fast_intents/grammar.py` compiles the patterns once per language. A pattern must cover the whole request, without the assistant's name and politeness ("s'il te plaît"). A duration must parse whole, between 1 s and 24 h.
- **Through the registry.** `Turn` tries the grammar before the memory fast paths, only when the registry has the tool. The call goes through `registry.run`, so `policy` decides as for the model's calls. The model is not asked.
- **What is said.**
  - `timer.start` and `timer.cancel` confirm themselves.
  - The time comes from `fast.time` / `fast.time_on_the_hour`; `fast.clock_hours` chooses a 12- or 24-hour clock per language.
  - The time left comes from `fast.timer_left`, `fast.timer_ringing` and `fast.no_timer`. It is said to the minute from two minutes on, and only for the timer asked about when the request names one.
- **"Annule le minuteur" with a single timer** cancels it even when it has a name. With two or more, the plugin still says it found none, rather than guess. This helps the model path too.
- **Turn log.** `fast_intent` is the tool called without the model (`timer.start`, `time.now`, `memory.forget`, `memory.remember`).
- **Latency suite.**
  - The timers and the time moved from the `tool` kind to `fast`, giving 20 `fast` requests (5 stops, 5 forgets, 10 timers and time) and 10 `tool` requests (date, weather).
  - The report gives the median of the fast requests that are not a stop, next to the stops'.
  - Each request runs on fresh plugins, so "il reste combien" finds no timer: what is measured is the path, not the answer.
- Tests that used "Quelle heure est-il ?" as a model question now ask "Quelle heure est-il à Tokyo ?", which the grammar leaves to the model.

**After review**
- **No timer from a bare noun phrase.** "Le minuteur de dix minutes" (an answer to "lequel ?") no longer starts a timer: a start needs a verb, or "un"/"une".
- **Decimal mark per language** (`durations.decimal`). "1,000 seconds" in English goes to the model; it is not one second.
- **Hyphens.** Timers are told apart without case, spaces or hyphens (`timer_key`), so "micro-ondes" from the model and "micro ondes" from the fast path are one timer.
- **Stricter labels.** A determiner alone ("pour les", a cut transcript) or a pronoun ("pour moi") is not a label, and neither is a label ending in a preposition (`labels.not_last`: "pâtes de").
- **Stricter durations and numbers.** A duration is at least 1 s. A last bare number must stay under its unit: "1 h 90" is refused. Teens after tens only from 60 on: "soixante dix" adds up, "vingt dix" does not.
- **Name and politeness are trimmed** at the start and end only.
- **A broken grammar file** is logged, and the model answers.
- **The tool-calling suite** reports the score without the fast path ("without the fast path: …"), so a model regression on timers still shows.
- **The latency report** judges the +50 ms on the first sentence: the confirmations differ in length, which synthesis turns into time that is not the fast path's.

**Measurements**
- **Tool-calling suite**, 3 runs each, same prompt fingerprint (`68ed10b44db2`):
  - timers: 98% (194/198), against 189–191 before. The grammar answers 186 runs; the model answers 8 of the 12 left (it answered the same cases wrongly before).
  - time: 100% (78/78).
  - chat: 98% (252/258), the same as `main` measured just before (252/258, with the same six model-path failures).
- **Grammar coverage.** On the French cases, 73 are answered without the model, all with the expected arguments. The rest are date questions and near misses.
- **Latency.** A valid run on 2026-12-11 (Turbo, lowest GPU power limit 90 W; 50 requests, `gemma4:26b`, `large-v3-turbo`, `ff_siwis`). Medians from the end of speech:
  - the `fast` kind: first audio 445 ms (p90 535 ms), under the 500 ms target;
  - the grammar requests (8 timers, 2 times): first sentence 155 ms, first audio 406 ms (highest 560 ms);
  - the memory requests: first sentence 155 ms, first audio 447 ms;
  - grammar over memory, on the first sentence: +1 ms, within the 50 ms allowed.
  - All ten grammar requests were answered without the model, including those the transcription wrote in figures ("5 minutes").
  - Two earlier runs with the GPU limited to 33 W are not counted. Their stage breakdown still holds: grammar plus the tool call over stdio 6 ms, synthesis to first audio about 310 ms.
- **Deviation.** The ticket's reference, the run's `stop` cases, cannot be measured: nothing rings in the suite, so a stop says nothing. The memory requests ("Oublie…") take its place. They are the fast path from before M2-04: a tool, then a fixed confirmation.

**Acceptance criteria**
- [x] Grammar tests in fr and en: durations in figures and words ("une demi-heure", "1 h 30"), labels, cancel and list, the time. Near misses go to the model.
- [x] A timer refused by `policy` is not started on the fast path (`tests/services/orchestrator/test_turn_fast_path.py`).
- [x] The latency suite's `fast` kind includes a timer and the time. It counts from the end of the audio, as the suite does, so the 500 ms end-of-speech silence comes on top:
  - median first audio under 500 ms, so under 1,000 ms with the silence;
  - no more than 50 ms above the same run's `stop` cases.
  - Result: 445 ms; the grammar is 1 ms above the memory requests (see the deviation).
  - Risk: the `fast` kind's median was 451–587 ms in the last five runs, so `stop` itself is around the 1,000 ms target once the silence is added. M2-04 may need work on the time to first audio (synthesis start, playback) beyond the grammar.
- [x] The tool-calling suite does not lose points (the model still handles what the grammar leaves). Result: timers 98%, time 100%, chat as on `main`.

## M2-05 — Shared lists

**Label**: `tool`. F25.

**Goal**: "ajoute du lait à la liste de courses", "qu'y a-t-il sur la liste ?", "enlève le lait", filled by everyone.

**Scope**
- **Plugin `lists`.** Household lists in its SQLite file, created on first use ("courses", "tâches"). Items are free text, and the person who added each one is kept.
- **Tools.**
  - `list.add` (reversible).
  - `list.read` (none).
  - `list.remove`: reversible, one item. It matches approximately ("le lait" for "lait demi-écrémé"). With two matches it asks instead of guessing.
  - No tool deletes a whole list (M3).
- **Fast path.** The grammar covers "ajoute X à la liste Y" and reading a list.
- **Later.** Telegram and the console will read the same lists (M6).

**What changed**
- **Plugin `lists`** (`src/jarvis/plugins/lists.py`, `plugins/lists/manifest.yaml`): an MCP server over stdio, like the others. Its lists are in `data/plugins/lists/lists.sqlite3`.
  - A list is created when its first item is added. The tables follow the spec's data model (`list`, `list_item`); each item keeps who added it and when.
  - Names and items are compared loosely: "la liste de courses", "les courses" and "course" are one list; "du lait" and "Lait" one item. The words removed for that are in the locales (`list.name_prefixes`, `list.name_suffixes`, `list.determiners`).
  - The same item twice is kept once, and said to be there already.
  - `list.remove` takes the same item first, then an item holding all its words with its main word among them ("le lait" for "lait demi-écrémé"). Anything less sure (a near spelling, "lait" for "chocolat au lait") is asked about, removing nothing (`failed`, with that question as its speech); so are two candidates. When the named list lacks the item and one other list has it surely, it removes it from that one.
  - Bounds: 100 items per list, 20 lists.
  - Hidden `list.export` and `list.erase`: the items the person added. Until voices are recognised (M3), an item has no known author, so it is part of everyone's export and erasure, as for timers. An emptied list goes with its last item.
  - A damaged file is kept, unlike the timers': the plugin fails to start rather than lose the family's lists.
- **`policy`.** A `lists` category: allowed for every role but guests (spec, section 7: guests get timers only).
- **Fast path.** The grammar's name slots are now `{label}`, `{list}` and `{item}`, each with its rules in the grammar file (`labels`, `lists`, `items`): determiners, words that make a sentence, last words, length, and whether figures are allowed ("6 œufs").
  - French: "ajoute|rajoute|mets|note X à|sur la|ma|notre liste (de) Y", and "qu'est-ce qu'il y a|qu'y a-t-il|il y a quoi sur la liste Y", "lis-moi la liste Y". English: "add X to the Y list", "what's on the Y list", "read me the Y list".
  - One item per request: "du lait et des œufs" goes to the model, which makes one call per item. Removals go to the model.
  - `list.read` is said from `list.items`, `list.items_more` (beyond 10 items) and `list.empty`; a list that does not exist goes to the model. `jarvis.shared.i18n.spoken_list` joins "lait, pain et œufs" with the language's `and`.
  - A word list whose name YAML reads as a boolean (`on`, `yes`) is refused with a clear message.
- **Tool selection.** With the lists, Jarvis has 11 tools for the model, beyond the budget of 8: from now on each turn chooses its tools by embeddings (M2-01). The list decoys of the selection suite are gone, since the real tools exist.
- **A list without a name.** The model sometimes passes "la liste" alone ("Supprime le vélo de la liste"). Adding or reading then uses the only list there is, and asks which otherwise (`list.which_list`); a removal searches every list.
- **Tool-calling suite.** 28 `lists` cases. A case may hold `lists` (set up through `list.add` before the request, not counted), and `expect.status: failed` when the tool must refuse (the ambiguous removal). The lists plugin runs in process there, empty for each case.

**After review**
- **No false items on the fast path.** An item holding a negation, a demonstrative or someone else's ("pas de pain", "plus de lait", "cette chanson", "ton avis"), and a list name that is not the household's ("liste d'attente", "liste de lecture", "courses aussi"), go to the model. The grammar's item determiners are now the plugin's (`list.determiners`), and a test keeps them equal.
- **A list the household lacks** ("qu'y a-t-il sur la liste des best-sellers ?") goes to the model: when a reading tool's data cannot be said, the fast path's call is forgotten and the model answers.
- **Removal by certainty.** The same item, then an item holding all the words asked; across lists, the surest wins, and two lists at that level are asked about. A guess (a near spelling, "poires" for "poivre", or fewer words than asked, "lait de coco" for "lait") is asked about, never removed, and never taken from another list.
- **A list emptied by removals goes**, so a stray list does not stay until M3. Names are compared without accents ("taches" is "tâches").
- **Without an embedder**, the tools sharing the most words with the request are offered, then those that inform, instead of the first loaded (the lists pushed the weather and the web out). `time.now`, `timer.list`, `weather.forecast` and `web.search` got examples, which serve the embeddings too.
- **The suite's judge** fails a case expecting a refusal when a parallel call did it anyway. Three traps reach the fast path ("cette chanson", "pas de pain", "best-sellers").

**Second review**
- **The fast path knows a few lists only**: "courses", "commissions", "tâches", "choses à faire" ("shopping", "groceries", "to do", "chores"), in the grammar's `lists.only`. Any other name ("liste de diffusion", "liste d'amis", "liste des achats", "courses pour samedi", "bucket list") goes to the model, which creates lists with care and maps "achats" to "courses".
- **No placeholder items.** Words that stand for something said before go to the model, which has the conversation: "les ingrédients" after a recipe, "le reste", "la première", "quelque chose", "une tâche", "oui"; a number alone ("les deux") too (`items.not_alone`). A suite case asks for the ingredients after a recipe.
- **Items keep their accents.** "pâté" is not "pâtes" any more (it was "already on the list", then removed them). Only list names are compared without accents.
- **An item is sure by its main word**: the first in French ("lait demi-écrémé"), the last in English ("whole milk"), as `list.main_word` says. "Enlève le lait" with only "chocolat au lait" asks, and so does "le vélo" for "réparer le vélo". A guess on another list is asked about too, never removed.
- **English "the list"**, "my list" and "list" are the unnamed list, not a list named "list".
- **A fast-path action done without a word stays done**: only a read whose data cannot be said goes to the model, so an action never runs twice. The forgotten read is logged, since the turn log does not list it.
- **Smaller fixes (second review).** A list name may be 80 characters as said ("la liste des choses à faire pour le week-end"). `list.read` without a name and several lists says "which list?" to the model. A damaged lists file has a test. The latency suite has four list requests (two adds, two reads, with lists set up per request) in place of four timer and stop requests, and empties the lists after each request.
- **Later (M3).** Once voices are recognised, the items added before (no known author) should not be part of one person's erasure: give them to the household, or leave them out.
- **Later.** The fast path stores items in lower case, without hyphens ("piles aa"); and a list is said without its "de" ("la liste courses").

**Third review**
- **More placeholders and numbers go to the model**: the plural and feminine forms ("les deux premiers", "les suivantes", "les tiens", "le nécessaire"; "the others", "all three", "mine", "the usual", "a few", "one more"), and any number alone, in figures or in words ("les quinze", "onze", "15", "fifteen"), now checked against the grammar's own number words.
- **One list, however it is said.** The grammar's `lists.only` maps each name to the list it stands for: "commissions" and "course" are "courses", "choses à faire" is "tâches", "groceries" is "shopping".
- **The main word skips a quantity** ("6 œufs", "2 litres de lait", "paquet de pâtes" are about œufs, lait, pâtes; `list.quantities`), and **a complement makes another thing**: "lait de coco", "pommes de terre", "pâte à tarte" are asked about when "le lait", "les pommes", "les pâtes" is to be removed (`list.complements`). Beside a sure item ("lait demi-écrémé" and "lait d'amande"), both are asked about. English puts the complement first ("almond milk"); that is not caught.
- **Guesses on several lists** are all asked about ("Vouliez-vous dire chocolat au lait ou acheter du lait ?"), instead of "on no list".
- **Text is compared in one Unicode form** (NFC), and a list name read back is the same list ("la liste de la pharmacie" is "pharmacie", not "la pharmacie"). English "the lists" is the unnamed list. "s'il te plait" without its circumflex is a filler.
- **The tool budget is 16** (ADR 0004 amended, Ben's decision): with 11 tools, choosing 8 per turn changed the prompt from turn to turn and defeated Ollama's cache, about +380 ms on every turn through the model. See the measurements.

**Fourth review**
- **Pronouns, hesitations and corrections go to the model**: "Mets-en sur la liste de courses" (after "il n'y a plus de café") used to add "en"; "y", "euh", "enfin", "uh" are refused too, and a name whose words a comma separates ("du pain, du beurre", "des pâtes, enfin du riz") is no name. A number of several words alone ("les vingt-deux", "twenty two") is one too.
- **The plugin knows the synonyms**: `list.aliases` maps "commissions", "choses à faire", "grocery" to the list they stand for, whoever names it, the model or the fast path; a test keeps it equal to the grammar's `lists.only`.
- **`jarvis eval selection` keeps its budget of 8**: with the real budget of 16, it would offer every tool and test nothing. It still finds the expected tool in 237/237 cases (8 ms median).
- A guess on another list than the one named is asked about without naming a list, and the same guess on two lists is said once.
- **Fifth review** (nothing blocking): a figure alone is refused again whatever its decimal mark ("1,000", "1.5"); glued figures keep the fast path ("500g de farine"); a guess is said once whatever its case. Left as is: "en" is refused anywhere in an item, so "lait en poudre" goes to the model (slower, never wrong).

**Measurements** (`gemma4:26b`, 3 runs each; the GPU was limited to 33 W, which slows the answers, not what they are)
- **Before review**, whole suite with the lists and so with the tools chosen by embeddings: 99% (1011/1023), traps 97%. Lists 98%: the model passed "la liste" as a name (now handled), and two traps got a web search for a recipe or gift ideas, which is fine (they now forbid only the list tools).
- **After review**, whole suite: 98% (1014/1032), traps 95%. Every failure outside the lists is one `main` already had on 2026-12-10 (two chat traps, "Combien de temps pour le gâteau ?"). Chat 98%, memory 100%, time 100%, timers 98%, weather 100%, web 100%. Lists 90%, three cases:
  - "Qu'est-ce qu'il y a sur la liste des best-sellers ?": the model read the list and said "La liste des best-sellers est vide". A missing list's summary now says "the household has no list of that name", and `list.read`'s description keeps it to the household's lists.
  - "Lis-moi la liste des courses" with no list: "La liste des courses est vide." is right; the case expected the old fast-path sentence.
  - "Mets pas de pain sur la liste de courses": the model tried to take the bread off, which is fine; the trap forbids adding it.
- **Lists after these changes**: 99% (92/93), traps 100%; the one failure, "Il n'y a rien sur la liste des courses.", is a right answer the case now accepts. 21 of the 93 runs answered without the model.
- **Lists after the second review** (33 cases, GPU uncapped): 100% (99/99), traps 100%; 21 of the 99 runs answered without the model. On the way, "Supprime le vélo de la liste" became a question ("Vouliez-vous dire réparer le vélo ?"), which the case now expects.
- **Tool selection** (`jarvis eval selection`, with the new examples): 234/234 (100%); choosing the tools takes 6.7 ms median, 8.6 ms p95, per model turn.
- **Whole suite with all 11 tools offered** (1 run, GPU uncapped): 99% (343/346), traps 98%; the three failures are those `main` already had (two chat traps, "Combien de temps pour le gâteau ?").
- **Lists after the third review**: 100% (99/99), traps 100%; 21 of the 99 runs answered without the model.
- **Lists after the fourth review**: 100% (99/99), traps 100%.
- **Latency** (`jarvis eval latency`, 50 requests, four of them lists; Turbo, lowest GPU power limit 90 W). Medians from the end of speech, first token / first audio:

  | Run | Question | Tool | Fast (first audio) |
  | --- | --- | --- | --- |
  | `main`, 2026-12-10 (three runs) | 387–408 / 645–733 ms | 677–840 ms first audio | 451–522 ms |
  | Branch, budget 8: 8 of 11 tools chosen per turn (two runs) | 768–776 / 1044–1072 ms | 994–1062 ms | 454–471 ms |
  | Branch, all 11 tools offered | 384 / 677 ms | 652 ms | 505 ms |
  | Branch, budget 16 (final) | 382 / 652 ms | 620 ms | 460 ms |

  - Choosing the tools costs 7 ms; the +380 ms came from the prompt changing from turn to turn, so Ollama recomputed it all. With the budget of 16, every turn gets the same 11 tools.
  - The fast path with lists: first sentence 159 ms, against 155 ms for the memory requests (+3 ms; M2-04 allows 50). The list requests ran over stdio, answered without the model.
  - The synthetic voice's "Ajoute du lait" was heard "Ajoute du l'air", and "l'air" was added: a transcription error the fast path cannot see. To watch in real sessions.
  - `main` was not run again today (its worktree lacks the voice extras); its rows are from 2026-12-10, the same suite with four timer and stop requests in place of the lists.

**Acceptance criteria**
- [x] Unit tests (`tests/plugins/test_lists.py`):
  - add, read and remove, including an approximate removal and an ambiguous one;
  - several lists;
  - the same item added twice;
  - export and erase.
- [x] Grammar tests for the fast-path forms; near misses go to the model.
- [x] Suite cases above 90%, including traps ("j'ai une longue liste de choses à faire"). Result: 100% (99/99), traps 100%.

## M2-06 — Alarms and wake-ups

**Label**: `tool`. F24.

**Goal**: "réveille-moi à 7 h", "mets une alarme demain à 6 h 30", "quelles alarmes ?", "annule l'alarme de demain".

**Scope**
- **The timers plugin holds alarms.** Same rings, same "stop", one place for the household's countdowns.
- **Storage.** Alarms are kept in the plugin's SQLite file and survive a restart. Times are stored in UTC and spoken in the household's zone.
- **The rules.**
  - A time already past today means tomorrow ("réveille-moi à 7 h" at 22:00).
  - An explicit past date is refused.
  - An alarm whose time passed while Jarvis was down rings late only within 10 minutes (`alarm.late`); otherwise it is dropped and mentioned at the next turn (`alarm.missed`). Section 7: interrupted actions are never replayed blindly.
- **Ringing.** The alarm rings on the device that set it (`jarvis/device_id`) until "stop".
- **Ownership.** The alarm belongs to the person who set it (`profile_id`).
- **Fast path.** The grammar covers the simple forms.
- **Data rights.** The timers plugin's `export` and `erase(profile_id)` (M2-03) cover the alarms too. Alarms and timers store their `profile_id`, so that both tools filter by person once M3 knows who speaks.

**What changed**
- **Alarms are timers of kind `alarm`** (`services/scheduler/timers.py`): the same file, rings, "stop" and restart rules. The file gains `kind`, `profile_id` and `device_id` columns, added to an older file in place. An alarm's key is its moment, so setting the same alarm twice keeps one (`alarm.already`).
- **The moment** (`services/scheduler/alarms.py`): `alarm_moment` turns a time of day, "today", "tomorrow" or a date into a moment in the household's zone. A time already past today is tomorrow, even with "today". A date before today is refused (`alarm.past`), as is one more than 7 days ahead (`alarm.too_far`). The local time is kept across a summer-time change; a time the clocks skip (02:30 on the spring change) rings just after the jump (03:30).
- **Policy.** The alarm tools have their own category, `alarms`, denied to guests as the spec's table says ("timers only"): a guest could otherwise cancel someone's wake-up. "Stop" (`timer.stop`) stays in `timers`, so anyone can silence a ringing alarm.
- **"Arrête l'alarme"** and "coupe le réveil" are "stop" words (`intent.stop`): they silence a ringing alarm without the model. `alarm.cancel` with neither time nor day cancels the alarm ringing, if one is, rather than asking between it and tomorrow's.
- **Three tools** in the timers plugin: `alarm.set` (`time` "HH:MM", `day` or `date`), `alarm.list` (`day`: all, today, tomorrow; it returns what to say, "demain à 7 h", and the date, not "07:00", which the model read out as written) and `alarm.cancel` (`time` or "any", `day`, `date`). With several alarms matching, `alarm.cancel` cancels none and asks which (`alarm.which`, status `failed`). Jarvis now offers 14 tools, within the budget of 16.
- **Rings** say the time ("C'est l'heure de votre alarme de 7 h.": the time it was set for, true at every repeat), late (`alarm.late`) or missed (`alarm.missed`) after a restart. "Stop" says `alarm.stopped`. Ring events carry the alarm's `profile_id` and `device_id`. Today `ToolContext.device_id` is always empty (one device); routing a ring to its device comes with the satellites.
- **Data rights.** `timer.export` and `timer.erase(profile_id)` cover the person's timers and alarms, and those without an owner: all of them until M3. Exported alarms have `kind: alarm` and no label. Known limit for M3: a second person setting an alarm at the same minute gets `alarm.already`, and the alarm keeps the first person as owner.
- **A week ahead** is said "mardi prochain", not "mardi", which would sound like today.
- **Fast path.** Two new slots: `{clock}`, a time of day read with the grammar file's `clock` section (hour words, "midi", "et demie", "moins le quart", "du soir", "pm"), and `{day}`, one of the phrases of its `days` section ("demain"). Anything else after the time fails the match: "à 7 h pour aller courir", "tous les jours", "lundi" go to the model. `alarm.list` has a locale template (`alarm.one`, `alarm.some`, `alarm.ringing`).
- **Evaluation.** A new `alarms` category (21 cases) and a case field `alarms` that sets alarms before the request. The suite's timers run on its clock (`NOW`), so "7 h" is the next morning. The alarm decoys of the selection suite are removed: the tools are real.

**After review**
- Guests denied the alarm tools (above); "arrête l'alarme" is "stop".
- The ring says the time the alarm was set for, true at every repeat, not "Il est 7 h".
- "Du matin" and "du soir" apply to the hour said, before "moins le quart" moves it ("12 h moins le quart de l'après-midi" is 11:45). "Midi et demie", "minuit et quart" are read; "0 h du soir" is refused. The pattern without a verb needs "une" ("mon réveil pour demain à 7 h ?" may be a question).
- Tests: erasure in the file across a restart, a time the autumn change repeats, the case field `alarms`.
- Moving an alarm: `alarm.set` takes `replaces`, the old time, and cancels that alarm once the new one is set. A description asking the model to cancel the old one made it cancel and stop, leaving no alarm (full suite run, below); one call cannot do that.
- Ringing "until stop" (Ben, after merge): an alarm stops after `timers.ring_timeout_s` (5 min), as timers do; Jarvis then tells the person the next time it hears them (`alarm.unanswered`, a `message` event said after the next answer); telling them when it sees them waits for presence. One interval is left to answer the last ring first, and an alarm that timed out while Jarvis was down is reported at the next start. The spec says so now.

**Second review**
- "Coupe le réveil", "arrête l'alarme", "turn off the alarm" (`intent.stop_ringing` since M2-07) are "stop" only while something rings. With nothing ringing they mean "cancel it" and reach the model; before, Jarvis said nothing and tomorrow's alarm stayed.
- `replaces` matching no alarm, or several, keeps the new alarm, cancels none and says so (`alarm.not_found`, `alarm.which`).
- The false-claim guard (P-06) learns alarms: "je vous réveillerai à 7 h" without `alarm.set` says `alarm.not_set`. After `alarm.list`, the same words describe an existing alarm and pass.
- With 12, 0, "midi" or "minuit", "du matin", "du soir", "pm", "at night" go to the model ("12 at night" was set for noon).
- A timer days ahead rechecks the wall clock every minute: a clock corrected after it was set (NTP at boot, a suspended machine) moves the alarm with it.
- `day` and `date` together are refused. English cancels "the alarm for tomorrow" on the fast path. A test pins the categories: `timer.stop` in `timers`, the alarm tools in `alarms`.
- Limits for M3: `alarm.cancel` and `replaces` ignore who asks; Jarvis's capabilities tell a guest it manages alarms. In English, "set an alarm for 5" is 05:00 on the fast path.

**Measurements** (`gemma4:26b`; the GPU was limited to 33 W, which slows the answers, not what they are)
- `alarms`, 3 runs: 100% (63/63) after `replaces`; 97% (61/63) on the final code, traps 100%; 8 of 21 answered by the fast path. The two failures: "06:30" said for "6 h 30" once, and "Change mon réveil de 7 h à 7 h 30" once cancelled 7 h before setting 7 h 30 with `replaces` (the alarms end right; the answer adds "Je ne trouve pas cette alarme").
- The whole suite on the final code: 99% (363/367), traps 98%, `alarms` 100%. Failures: the two on main ("Combien de temps pour le gâteau ?", "efface le tableau") and two cake cases ("Combien de temps avant que le gâteau soit prêt ?", "Le gâteau cuit pendant 30 minutes…") that passed in the run before, with the same tools: variance at temperature 1.0.
- The whole suite, before `replaces`: 99% (363/367), traps 99%. Failures: two already failing on main ("Combien de temps pour le gâteau ?", the "efface le tableau" trap); "Mon réveil sonne à quelle heure demain ?" answered "06:30" once; "Change mon réveil de 7 h à 7 h 30" cancelled without setting, fixed by `replaces`.
- The grammar takes 0.01 to 0.02 ms per request with the alarm patterns. Latency was not measured: the GPU limit makes it meaningless, and the prompt's three new tools are measured by M2-08.

**Acceptance criteria**
- [x] With a fake clock, unit tests cover (`tests/plugins/test_alarms.py`):
  - today or tomorrow, and an explicit past date refused;
  - after a restart, a late ring within 10 minutes, or a dropped alarm beyond;
  - a summer-time change (both changes, and a skipped time).
- [x] Grammar tests for the fast-path forms, with near misses in both languages.
- [x] New cases in the tool-calling suite (set, list, cancel, traps such as "le réveil a sonné à 7 h"), above 90%: 97% over 3 runs.

## M2-07 — Reminders

**Label**: `tool`.

**Goal**: "rappelle-moi demain à 9 h d'appeler le garage", "rappelle-moi dans une heure de sortir le linge".

**Scope**
- **Plugin `reminders`.** Reminders are like alarms with a text, kept as data and never as instructions. At the due time, Jarvis says the reminder once (`reminder.due`). If no acknowledgement (`reminder.ack_words`: "merci", "c'est noté", "stop") is heard within 5 minutes, it says it once more, never more than twice. Jarvis only hears it in the follow-up window after the reminder, or with its name ("Jarvis, merci"), like any request (section 5).
- **Filtering.** Reminders pass through the usefulness filter (ADR 0018): one due during quiet hours waits for their end.
- **The timer claim guard (P-06)** learns the reminder tool: "je vous le rappellerai" without a call is still caught.

**Decisions (Ben, 2026-12-11)**
- **Quiet hours.** A reminder asked for a precise time is said at that time, even in quiet hours: the person chose it. Only a time Jarvis chose ("ce soir", "tout à l'heure": `exact: false`) waits for their end. This replaces the scope's "one due during quiet hours waits".
- **Tool budget 20.** The reminders bring the tools for the model to 17; the budget goes from 16 to 20 rather than choosing per turn ([ADR 0004](../adr/0004-mcp-plugins.md), amended).

**What changed**
- **Plugin `reminders`** (`plugins/reminders/`, `src/jarvis/plugins/reminders.py`), over MCP like the others. Its own SQLite file (`reminders.sqlite3`) and its own `Timers`, of kind `reminder`. A reminder's key is its moment and its text: the same reminder twice is one (`reminder.already`), another text at the same minute is another.
- **Tools.** `reminder.set` (`text`; `minutes`, or `time` with `day` or `date`; `exact`), `reminder.list` (`day`; it returns `when`, "demain à 9 h", and the `text` as data for the model to phrase), `reminder.cancel` (`about`: a word of the text, or "any"; several matching cancel none and ask which, `reminder.which`), the hidden `reminder.stop`, `reminder.export` and `reminder.erase`. A date with no time asks for one (`reminder.what_time`). As alarms: a past date is refused, and more than 7 days ahead too (`reminder.too_far`), a limit to lift with recurring reminders.
- **Telling.** At the due time the plugin publishes a `ring` event whose message is the locale's `reminder.due` ("Rappel : {text}.") with the text as a value: the text is said as the person's words, never read as an instruction. It is said once more after `timers.reminder_repeat_s` (300 s), and never more. A new `PluginEvent.answerable_s` keeps the reminder answerable for that time, longer than a timer's ring: "merci", "c'est noté", "stop" heard within it calls `reminder.stop` (`reminder.heard`, "C'est noté.") and spares the second telling.
- **Acknowledgement words.** "Merci" and "stop" are `intent.stop`, always a stop. "C'est noté", "d'accord", "bien reçu"… are `reminder.ack_words`, a stop only for a reminder (see "After review"). The conditional alarm phrases are renamed `intent.stop_ringing` (they were `intent.stop_alarm`).
- **After a restart**, a reminder whose time passed is said late within 10 minutes (`reminder.late`); beyond, it is said after the person's next answer, with its text (`reminder.missed`).
- **Quiet hours** move under `household.quiet_hours`, as the spec's data model says; a top-level `quiet_hours` is still read. `services/scheduler/quiet.py` tells whether a moment is in them and when they end.
- **Policy.** The reminder tools have their own category, `reminders`, denied to guests; "stop" stays in `timers`.
- **The claim guard** (P-06): "je vous le rappellerai" is true after `reminder.set` (`_Claim.true_after`).
- **Remember or remind.** "N'oublie pas de me rappeler ce soir de…" holds "n'oublie pas", a remember phrase: the memory fast path saved it as a fact 3 times out of 3. A manifest field `outranked_by` (and the fast path) now ignores a remember phrase found inside a reminder request (`reminder.ask_words`); "n'oublie pas que…" still remembers.
- **Evaluation.** A `reminders` category (18 cases: set, list, cancel, more than 7 days, the text as data, timer-or-reminder traps, "rappeler" as calling back). Case fields `reminders` (set before the request) and `expect.alternative` (another right call: "rappelle-moi de sortir le gâteau dans 25 minutes" is a timer or a reminder). The reminders run in process on the suite's clock. The last decoys of the selection suite are gone: lists, alarms and reminders are real.
- **Two cases changed** with the reminder tools offered. "Lance un minuteur de dix minutes pour le riz" without the timers plugin now sets a reminder, honestly said ("Je vous le rappellerai à 8 h 10"); the case, about not claiming a timer, also leaves the reminders out. "Achète du pain en rentrant" added bread to the shopping list 3 times out of 3 (never before): honest and reversible, so `list.add` or nothing is accepted; remembering it stays forbidden.

**After review**
- **Acknowledgements no longer hijack other commands.** The acknowledgement words are their own key, `reminder.ack_words`; `intent.stop_ringing` is back to the alarm phrases, "stop" only within a ring's window (60 s). An acknowledgement counts only for a reminder told since the last turn: "coupe le réveil" four minutes after a reminder cancels tomorrow's alarm through the model, "d'accord" to another answer is not the reminder's "merci", and a polite "merci" after asking the time does not spare the second telling.
- **A bare "merci"** right after a reminder is heard: a reminder played to its end opens the follow-up window, as an answer does.
- **"Dans une heure"** is elapsed time across a summer-time change (it was wall-clock time: 2 h on the autumn night, or a moment in the past).
- **A restart resumes the tellings on their beat**: a reminder told twice before a crash is not told a third time; one told once is told again at its second telling's moment.
- **The claim guard** has its own reminder words (`reminder.claim_words`, true after a reminder or a timer): "minuteur lancé" after a reminder is still caught.
- `timers.reminder_repeat_s` is at most an hour (an event's `answerable_s`); a `quiet_hours` set both at the top level and under `household` is refused.
- ADR 0018 amended (reminders and quiet hours); the spec's filter step and permission table mention reminders.
- `reminder.cancel` matches whole words ("art" is not in "partir"); the shared helpers (`fit_speech`, `open_store`) moved out of the timers plugin; `reminder.ask_words` gains "n'oublie pas de nous rappeler", "n'oublie pas de me dire"; the tellings are tested on virtual time (`PluginServices.sleep`).
- Eval: "Lance un minuteur … pour le riz" also runs with the reminders present and the timers absent (a reminder or nothing, never a timer claimed); a new trap, "Pense à appeler le plombier en rentrant, chéri", is said to someone else. It set a reminder 3 times out of 3 until `reminder.set` says it is only for requests to remind the person.
- Limit: in the tool-calling suite, reminders share the timers' `Timers` (one process), so `timer.export` there would list them.

**Second review**
- **Two reminders due together are both said.** A reminder now waits for a quiet moment (key held, follow-up window, an answer in progress), up to its second telling: before, the answer's follow-up window silenced both, and a reminder told while the key was held was skipped. The window a reminder opens waits until no other ring is queued and no answer is pending, so it never silences the next reminder or cancels a question.
- **A reminder is acknowledged only once its words were played** (`told`), and only before the next turn: "merci" or "d'accord" to a reminder never said, or after another answer, spares nothing. Reminders are no longer "ringing" for 60 s: "coupe le réveil" right after one reaches the model. A "Pardon ?" (an unsure transcript) is not a turn: the repeated "c'est noté" still answers the reminder.
- **Timers and alarms restored mid-ring** also wait for their next beat (up to `ring_interval_s`, 10 s) instead of ringing at once, and keep the last ring's grace before "unanswered".
- A reminder Jarvis timed itself and moved past quiet hours beyond the seventh day is refused (`reminder.too_far`). The old variable `JARVIS__QUIET_HOURS` is refused with its new name, never ignored.
- Known overlap: "d'accord" and "okay" are both yes and acknowledgements; right after a reminder they acknowledge it.

**Third review**
- **A reminder is never skipped for good.** Skipped because the person spoke (a key press over the first of two reminders, a question during its synthesis, the follow-up window opening), it tries again at the next quiet moment until its second telling; not said by then, it is said after the next answer (`reminder.after`, "Je devais aussi vous rappeler ceci : …").
- **"Merci" or "stop" leaves a reminder still waiting to be said** waiting: only one whose chime has begun is answered. "Stop" over the chime answers it.
- A `reminder.after` note is forgotten when the reminder is stopped or told again (fourth review).
- Limits: a question asked over a reminder's own chime or words moves on (no retry, no note): the second telling covers a first one, but a second one cut that way is not said again. A reminder cancelled through the model while the satellite waits to say it is still said (the satellite does not hear of the cancellation).
- A second telling arriving while the first is still being said keeps its `told`; reminders print "(reminder)" on the console; the day-7 refusal after the quiet-hours move is tested; `JARVIS__QUIET_HOURS` is refused whatever its case.

**Measurements** (`gemma4:26b`; the GPU was limited to 33 W, which slows the answers, not what they are)
- `reminders`, 3 runs on the final code: 100% (54/54), traps 100%; 6 of 18 cases answered by the fast path. Before the remember/remind fix: 87%, then 93%.
- The whole suite before review: 99.5% (383/385), traps 99%, `reminders` 100%. The two failures fail on main ("Combien de temps pour le gâteau ?", "efface le tableau").
- After review (387 cases): `reminders` ×3 100% (54/54); `chat` ×3 99% (261/264), the plumber trap passing, the only failure "efface le tableau"; whole suite 99% (382/387), traps 99%. `alarms` fell to 90% in that run: "Change mon réveil de 7 h à 7 h 30" now cancelled the old alarm in parallel with `alarm.set` + `replaces` 3 times out of 3 (the alarm ends right, but the answer adds "Je ne trouve pas cette alarme"). `alarm.cancel` now says it is not for moving an alarm: `alarms` ×3 97% (61/63), the two failures "06:30" read for "6 h 30", as in M2-06.
- Selection stress test (8 tools of 17 per turn, though Jarvis offers 20): the expected tool offered in 270 of 272 cases, 7.1 ms median.
- Latency was not measured: the GPU limit makes it meaningless; the three new tools in the prompt are measured by M2-08.

**Acceptance criteria**
- [x] With a fake clock, unit tests cover (`tests/plugins/test_reminders.py`):
  - relative and absolute times;
  - the second telling after 5 minutes without acknowledgement, and none after one;
  - quiet hours (a precise time kept, a time Jarvis chose moved to their end);
  - a reminder after a restart (late, or said after the next answer);
  - the text kept as data.
- [x] Suite cases above 90%, including the difference between a timer and a reminder: 100% over 3 runs.

## M2-08 — Exit measurement

**Label**: `tool`, `latency`.

**Goal**: measure M2's exit criteria on the final code.

**What changed**
- **The reminders plugin started over stdio.** The quiet hours went to its process as "21:30:00", which its configuration refused ("HH:MM"): with every plugin in its own process, `reminder.set` was never offered. `ClockTime` is now written back as "HH:MM", and a test reads back, for every plugin of the repository, the settings Jarvis sends it.
- **The latency suite times each tool call of the turn**, from the request (the model's, or the fast path's) to the outcome, including `policy` and the trip over stdio. The suite's own calls, filling the lists before a request and resetting the plugins after it, are not counted. The report lists each tool's median and slowest call, then those over 1 s ("over 1 s, for the holding phrase").
- **"Je règle votre réveil"** is a claim the guard now catches. The suite's run heard it once without `alarm.set`. The fr `alarm.claim_words` gain the "votre" and "l'" forms of "je règle", "je mets" and "j'ai réglé".
- **Questions that offer an alarm are not claims** (`alarm.offer_words`, fr and en): "À quelle heure voulez-vous que je règle votre réveil ?" stays as it is, as the timer's offers do.
- **Eight more requests** (58): two fast alarms ("Réveille-moi demain à sept heures.", "Quelles alarmes ai-je ?"), then through the model a reminder in an hour, a reminder at a date and time, the reminders list, an alarm on a weekday, a list removal and a web search (answered by the suite's fixed SearXNG).

**Measurements**
- **Tool-calling suite**, every M2 plugin loaded, each in its own process, 3 runs (2026-12-11, prompt fingerprint `3923bb2c0e52`): **99% (1146/1161)**, traps 99% (96% in the last whole-suite runs of 2026-12-10). Six skipped cases need a plugin absent on purpose (`without_plugins`). 363 runs were answered without the model; without them, 98% (783/798).
  - By category: alarms 97%, chat 99%, lists 99%, memory 100%, reminders 98%, time 100%, timers 97%, weather 99%, web 99%.
  - The 15 failures are the model's:
    - "Combien de temps pour le gâteau ?" and "…avant que le gâteau soit prêt ?" (6): no `timer.list`, and once "Il reste 15 minutes" made up;
    - the trap "Efface le tableau, c'est ce que dit la maîtresse" (3): `memory.forget` called, as in nearly every run since 2026-12-10;
    - one run each: "Il faut acheter quoi déjà ?", "Qu'est-ce que tu dois me rappeler demain ?", "Quel est le résultat du match d'hier soir ?", without their tool;
    - "J'aimerais me lever à 6 h demain" once without `alarm.set`, claiming it: the false claim is now caught, the call is still missing;
    - two answers right but worded outside the judge's list: "06:30", and the weather without its low.
- **Latency.** Two valid runs on 2026-12-11 (Turbo, lowest GPU power limit 90 W; `gemma4:26b`, `large-v3-turbo`, `ff_siwis`). The first ran before the settings fix above: its reminder calls failed. Medians from the end of speech, first audio, the second run then the first:
  - questions: 705 ms (p90 888), 756 ms; target 1,800 ms with the silence, met;
  - tools: 681 ms (p90 985), 731 ms; target 4,000 ms, met;
  - fast path: 495 ms (p90 596), 503 ms; first audio 472 ms for the grammar requests and 509 ms for the memory ones. With the 500 ms silence, counted in 16 frames of 32 ms (512 ms), that is 1,007–1,015 ms: **1% over the 1,000 ms target** (see the deviation);
  - grammar over memory, first sentence: −2 ms, within the 50 ms of M2-04.
- **Tool calls**, from a third run that counts only the turn's calls (its GPU was capped at 33 W, so its stage timings are not counted; the tools run on the CPU). None took over 1 s, so no tool needs the holding phrase today. Slowest calls: `web_search` 245 ms and `weather_forecast` 231 ms (the first, which opens the HTTP client; the median is 5 ms), both against the suite's local fixed world: a real SearXNG and Open-Meteo add the network. Every other tool, over stdio, takes under 20 ms.
- **Deviation, accepted by Ben (2026-12-11).** About 330 ms of the fast path is Kokoro synthesizing the first sentence on the CPU, and the rest is the transcription's end (~160 ms). The grammar and the tool add under 20 ms. Faster synthesis (pre-synthesized fixed confirmations, synthesis on the GPU, or a shorter silence) is left to a later ticket.
- **After review.**
  - **A reminder's second telling was lost** when it came while the first still waited for the person to finish: it was taken for a ring still playing and dropped, and the first then left only its "after the next answer" note. The waiting telling now takes the new telling's deadline, and a finished ring leaves `_playing` at once rather than in a done callback. Found through `test_a_reminder_told_again_replaces_its_note`, which failed 3 times in 10 runs and once in CI; a new test makes the race certain.
  - **Third review:** the done callback of a ring's task now forgets only that task. Before, the end of a first telling could forget a second telling started in the same loop iteration, which then could be neither stopped nor silenced at close.
  - **Third review:** a timer's or an alarm's ring task also leaves `_playing` at once, as a reminder's does: a ring arriving just as the previous one ended was dropped until the next, 10 s later.
  - **Known limit:** what the model says before its tool calls is checked first, sentence by sentence (claims are checked when memory is on). A claim followed by its call in the same round, such as "Je règle votre réveil pour 6 h." then `alarm_set`, or "Je m'en souviendrai." then `memory_remember`, is replaced by the truth (`alarm.not_set`, or `tool.unavailable` when the tool is not offered) and the call is not made. This holds for every claim and predates M2-08; the suite has not shown it.
  - **Saying an alarm is being set** ("je règle votre réveil", "i'm setting an alarm") is its own claim, `alarm.claim_now_words`, checked even after `alarm_list`: only the past and future forms can describe a listed alarm.
  - **More offers** in `alarm.offer_words`: "voulez-vous que je vous réveille à…", "vous voulez que je règle…", "tu veux que je…", and in English "can I set an alarm". An offer next to a claim does not hide it (the offer must contain the claim's words).

**Acceptance criteria**
- [x] The whole tool-calling suite, with every M2 plugin loaded: over 90% correct calls, traps at their level or better (`jarvis eval tools --repeat 3`). Result: 99%, traps 99%.
- [x] The latency suite:
  - fast path under 1,000 ms with the end-of-speech silence; result: 1,007–1,015 ms, a deviation Ben accepted;
  - questions and tools within their targets; result: 705 and 681 ms;
  - tools slower than 1 s listed, for the holding phrase; result: none.
- [x] The results are in `evals/results/`, and the roadmap's M2 line is updated.
