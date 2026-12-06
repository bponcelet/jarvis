# Plugins

One folder per plugin: an MCP server plus a `manifest.yaml` (technical spec, section 10). `tool-hub` loads the manifests; `policy` decides from them; the console lists their `egress` so the family sees what leaves the house.

`weather/manifest.yaml` is the reference example.

**Prototype (ticket P-05).** Plugins run inside the Jarvis process: `transport: in-process`, with an `entry` "module:function" that returns one handler per tool. MCP servers over stdio come with milestone M2; until then `tool-hub` skips stdio manifests.

Two rules come from Ollama 0.21 with Mistral Small 3.2, which otherwise drops the call silently (no text, no error); the manifest loader enforces them:

- no parameter called `name` (use `label`);
- at least one required parameter per tool (without one, the model writes no arguments).
