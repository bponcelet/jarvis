# Plugins

One folder per plugin: an MCP server plus a `manifest.yaml` (technical spec, section 10). `tool-hub` loads the manifests; `policy` decides from them; the console lists their `egress` so the family sees what leaves the house.

`weather/manifest.yaml` is the reference example.

**Prototype (ticket P-05).** Plugins run inside the Jarvis process: `transport: in-process`, with an `entry` "module:function" that returns one handler per tool. MCP servers over stdio come with milestone M2; until then `tool-hub` skips stdio manifests.

Two rules come from Ollama 0.21 with Mistral Small 3.2, which otherwise drops the call silently (no text, no error); the manifest loader enforces them:

- no parameter called `name` (use `label`);
- at least one required parameter per tool (without one, the model writes no arguments).

The loader also refuses a schema entry without a value. In YAML, a comma inside `{...}` cuts the text: `{type: string, description: The query, in the user's language.}` gives a key `in the user's language.` with no value, sent to the model as is. Write parameter schemas on several lines.

Tool descriptions steer the model as much as the prompt does. A tool that only reads (`timer.list`) says when not to call it, otherwise the model calls it to check an action it just took.
