# 0004. Every integration is an MCP plugin with a manifest

- Status: Accepted
- Date: 2026-12-02

## Context

Integrations must be addable per household and per profile without changing core code, and permissions must be enforceable outside the model.

## Decision

Each integration is an MCP server started by `tool-hub` and described by `manifest.yaml` (scope, tools, category, side effect, egress, secrets). `policy` decides from the manifest. Tool responses use a normalised envelope with `status: done | unverified | failed` and `untrusted: true` for external content.

## Consequences

Jarvis only announces success on `done`. The model sees at most 8 tools per turn, selected by similarity among those allowed for the profile.
