# Plugins

One folder per plugin: an MCP server plus a `manifest.yaml` (technical spec, section 10). `tool-hub` loads the manifests; `policy` decides from them; the console lists their `egress` so the family sees what leaves the house.

`weather/manifest.yaml` is the reference example.
