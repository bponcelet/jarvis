# Plugins

One folder per plugin: an MCP server plus a `manifest.yaml` (technical spec, section 10). `tool-hub` loads the manifests; `policy` decides from them; the console lists their `egress` so the family sees what leaves the house.

`weather/manifest.yaml` is the reference example.

Each manifest says, in `capability`, what the plugin lets Jarvis do, in every language of `locales/` ("donner la météo", "tell the weather"). The system prompt lists these phrases for the loaded plugins that `policy` allows, and nothing else: Jarvis does not offer what no plugin does, and a plugin added or removed changes what it says it can do (ticket M1-15).

A tool may give `examples`: requests it answers, per language. They are never shown to the model; with more tools than the budget (16, `tools.max_per_turn`), they help choose the tools of a turn (ticket M2-01): by embeddings, or by the words they share with the request when the embedder is missing (M2-05). Write requests a family would say, not the evaluation cases.

**Each plugin is an MCP server in its own process** ([ADR 0018](../docs/adr/0018-plugins-own-their-state.md), tickets M2-02 and M2-03): weather, web search, the timers, the memory and the lists (M2-05).

- **Manifest.** `transport: stdio`, with the `command` that starts it: `[python, -m, jarvis.plugins.<id>]`. `python` is Jarvis's own interpreter.
- **Module.** The plugin's module keeps its factory, the `entry` "module:function", which returns one handler per tool. It ends with `main("<id>", create)` from `jarvis.services.tool_hub.serve`, which serves those handlers over stdio.
- **Tests.** They load the same `entry` in process (`ToolRegistry.load(..., in_process=True)`). `transport: in-process` stays for test plugins only. In process, a plugin's events reach the registry's `on_event` as they would over stdio.
- **Configuration.** `config` lists the settings the plugin receives, such as `[tools.searxng_url]`. Only those settings reach its process, through `JARVIS_PLUGIN_CONFIG`, and only from the `household`, `timers` and `tools` sections; `memory` is for the memory plugin alone. A setting ending in `_path` arrives absolute, since the plugin runs in its own folder. No secret, `.env` file or Jarvis variable does. The MCP SDK adds about a dozen system variables Windows needs to start a process (PATH, SYSTEMROOT, TEMP, the user's folders).
- **Files.** The process runs in `data/plugins/<id>/` (`services.data_dir`), where it keeps its own data; that folder is not on its `sys.path` (`-P`). Its stderr goes to `stderr.log` there, never into Jarvis's logs. It logs at WARNING: never log a request's arguments or URL.
- **Timeout.** `timeout_s` sets it per tool (default 10 s); a slower call answers `failed`.
- **Hidden tools.** `hidden: true` marks a tool Jarvis calls itself, never the model: stop, export, erase.
- **Confirmations.** An irreversible tool names the locale sentence that restates it, `confirm: list.confirm_clear`, filled with its arguments. With `resolve: list.find`, a hidden tool of the same plugin that only reads gets the same arguments first: its data fills the sentence (the list's own name, not the model's words), and its failure ("no such list") is said instead of asking. It has the same category, is decided by `policy` as the call it serves, and resolves again at the yes: if it finds something else, nothing runs (M3-06).
- **Events.** With `events: true`, the plugin tells Jarvis about a ring or a reminder through `services.publish(PluginEvent(...))`. An event names a message of the locales, never free text, and only the repository's plugins are heard.
- **A child's filter.** With `safe_search: true`, a child's calls carry `ToolContext.safe_search == "strict"` (`jarvis/safe_search` in `_meta`); the plugin filters what it shows. Only a plugin that shows external content should ask: the others never learn which calls are a child's. Like speech and events, it is honoured for the repository's plugins only (M3-09, ADR 0018).
- **Rings and "stop".** A ring carries a `ring_id`, the same at each repeat. `stop` names the plugin's hidden tool that "stop" calls, through `policy`, with the ring ids Jarvis heard (`timer.stop`). A `message` event waits for the next answer and is said after it (`timer.missed`).
- **Start and stop.** `services.on_start` and `services.on_stop` hold what runs when the plugin starts serving and when it stops: the timers plugin restores its timers from `timers.sqlite3`, then closes the file.
- **HTTP client.** Build one client per plugin with `SharedClient`, not one per call: creating an `httpx.AsyncClient` costs about 150 ms on Windows.

Two rules come from Ollama 0.21 with Mistral Small 3.2, which otherwise drops the call silently (no text, no error); the manifest loader enforces them:

- no parameter called `name` (use `label`);
- at least one required parameter per tool (without one, the model writes no arguments).

The loader also refuses a schema entry without a value. In YAML, a comma inside `{...}` cuts the text: `{type: string, description: The query, in the user's language.}` gives a key `in the user's language.` with no value, sent to the model as is. Write parameter schemas on several lines.

Tool descriptions steer the model as much as the prompt does. A tool that only reads (`timer.list`) says when not to call it, otherwise the model calls it to check an action it just took.

A tool the model must never call on its own initiative names, in `offered_when`, a message of the locales that lists phrases separated by `|`. The tool is offered only when the request holds one of them, and a call to a tool that was not offered never runs. `memory.remember` uses `memory.remember_words` ("souviens-toi", "retiens", "note que"...): without it, the model stored plain news ("Mon frère arrive demain soir.") 5 times out of 5, whatever the prompt said. An optional `outranked_by` names another such message: a phrase of `offered_when` found only inside one of its longer phrases does not count. `memory.remember` is outranked by `reminder.ask_words`, so "n'oublie pas de me rappeler ce soir de…" asks for a reminder, not a fact (M2-07).

The model can also claim an action in words, using the very sentence the locales would say. When a request is clear enough to decide without the model, the orchestrator makes the call itself, through `policy` and the registry, like "stop". Memory works this way:

- "Oublie que…" about a known fact is handled in `services/fast_intents/forget.py`.
- "Souviens-toi que…" is handled in `services/fast_intents/remember.py`. The model is only asked to word the fact.
