# Plugins

One folder per plugin: an MCP server plus a `manifest.yaml` (technical spec, section 10). `tool-hub` loads the manifests; `policy` decides from them; the console lists their `egress` so the family sees what leaves the house.

`weather/manifest.yaml` is the reference example.

Each manifest says, in `capability`, what the plugin lets Jarvis do, in every language of `locales/` ("donner la météo", "tell the weather"). The system prompt lists these phrases for the loaded plugins that `policy` allows, and nothing else: Jarvis does not offer what no plugin does, and a plugin added or removed changes what it says it can do (ticket M1-15).

A tool may give `examples`: requests it answers, per language. They are never shown to the model; with more tools than the budget of 8, they help choose the tools of a turn (ticket M2-01). Write requests a family would say, not the evaluation cases.

**Prototype (ticket P-05).** Plugins run inside the Jarvis process: `transport: in-process`, with an `entry` "module:function" that returns one handler per tool. MCP servers over stdio come with milestone M2; until then `tool-hub` skips stdio manifests.

Two rules come from Ollama 0.21 with Mistral Small 3.2, which otherwise drops the call silently (no text, no error); the manifest loader enforces them:

- no parameter called `name` (use `label`);
- at least one required parameter per tool (without one, the model writes no arguments).

The loader also refuses a schema entry without a value. In YAML, a comma inside `{...}` cuts the text: `{type: string, description: The query, in the user's language.}` gives a key `in the user's language.` with no value, sent to the model as is. Write parameter schemas on several lines.

Tool descriptions steer the model as much as the prompt does. A tool that only reads (`timer.list`) says when not to call it, otherwise the model calls it to check an action it just took.

A tool the model must never call on its own initiative names, in `offered_when`, a message of the locales that lists phrases separated by `|`. The tool is offered only when the request holds one of them, and a call to a tool that was not offered never runs. `memory.remember` uses `memory.remember_words` ("souviens-toi", "retiens", "note que"...): without it, the model stored plain news ("Mon frère arrive demain soir.") 5 times out of 5, whatever the prompt said.

The model can also claim an action in words, using the very sentence the locales would say. When a request is clear enough to decide without the model, the orchestrator makes the call itself, through `policy` and the registry, like "stop". Memory works this way:

- "Oublie que…" about a known fact is handled in `services/fast_intents/forget.py`.
- "Souviens-toi que…" is handled in `services/fast_intents/remember.py`. The model is only asked to word the fact.
