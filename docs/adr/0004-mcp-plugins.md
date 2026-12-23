# 0004. Every integration is an MCP plugin with a manifest

- Status: Accepted, amended 2026-12-11 (tool budget, see below)
- Date: 2026-12-02

## Context

Integrations must be addable per household and per profile without changing core code, and permissions must be enforceable outside the model.

## Decision

Each integration is an MCP server started by `tool-hub` and described by `manifest.yaml` (scope, tools, category, side effect, egress, secrets). `policy` decides from the manifest. Tool responses use a normalised envelope with `status: done | unverified | failed` and `untrusted: true` for external content.

## Consequences

Jarvis only announces success on `done`. The model sees at most 20 tools per turn (8, then 16, until the amendments below), selected by similarity among those allowed for the profile.

## Amendment (2026-12-11, M2-05): a budget of 16

With the shared lists, Jarvis had 11 tools for the model, beyond the budget of 8, so each turn chose 8 by embeddings (M2-01). Choosing takes 7 ms, but the tools offered change from one turn to the next, so the start of the prompt does too, and Ollama reuses no cache: the first token of every turn through the model went from about 390 ms to 770 ms (latency suite, GPU at 90 W or more). With all 11 tools offered, it was back to 384 ms, and the tool-calling suite scored 99% (343/346, the three failures `main` already had), as with the selection.

The budget is now 16 (`tools.max_per_turn`, at most 32). Up to it, every allowed tool is offered, in load order, and the prompt stays the same from turn to turn; beyond it, the selection works as before. A short list still matters for small models and long prompts: the budget is reviewed, with the tool-calling and latency suites, before the tools outnumber it.

## Amendment (2026-12-11, M2-07): a budget of 20

The reminders bring the tools for the model to 17, one beyond the budget of 16. Ben chose to raise the budget to 20 rather than select per turn (the cache, above) or merge tools. Every allowed tool is still offered and the prompt stays the same from turn to turn. The tool-calling suite is measured with the 17 tools in M2-07; latency with the GPU at 90 W or more in M2-08.

## Amendment (2026-12-16, M3-04): the same tools whoever speaks

Once Jarvis knows who speaks, a tool list per role would change the start of the prompt at each change of speaker and lose the cache (above). Ben chose to offer every tool some role may use (or, from M3-05, a member a parent opened its cell for), whoever speaks; `policy` still decides each call for the speaker's role, and again at execution. A guest asking for a denied tool therefore reaches the decision, which leads to "qui me parle ?" (M3-04, PR 6). "Allowed for the profile" above now reads "offered to everyone"; M3-05 formalises the rule.
