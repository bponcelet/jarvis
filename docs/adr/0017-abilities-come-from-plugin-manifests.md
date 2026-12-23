# 0017. What Jarvis can do comes from the plugin manifests

- Status: Accepted
- Date: 2026-12-10
- Ticket: M1-15

## Context

In Ben's voice session of 2026-12-10, Jarvis offered "que j'appelle quelqu'un". It cannot call anyone. The system prompt named Jarvis's abilities in fixed text ("la météo, le web, les minuteurs…"), and it only forbade *claiming* an action, not offering one. A plugin removed would still be named; a plugin added, for example calling through Telegram, would not be.

Ben's decision: what Jarvis knows it can do, and offers, must follow the plugins installed and allowed for the person. If no calling or messaging plugin is installed, Jarvis never offers to call or send a message.

## Decision

- **Every plugin manifest has a `capability`.** It gives one short phrase per language, saying what the plugin lets Jarvis do ("donner la météo"). It is required, and is one line of at most 80 characters, without `<` or `>`, because it goes into the system prompt as is.
- **The system prompt lists only these phrases.** It takes the phrases of the plugins with a tool that `policy` allows for the person. Until selection by similarity (M2, ADR 0004), only the tools within the budget of section 10 are offered, so only their plugins are named. The rules name no ability of their own.
- **Nothing outside the list is offered.** Jarvis says it cannot do anything else, and offers no action outside the list. The rules give examples, as refusals qualified by "sans outil pour cela": calling, warning, contacting, sending, ordering, booking. A generic rule alone still leaked offers in 3 of 27 runs.
- **The phrase lives with the plugin.** A plugin brings its own phrase, like its tool descriptions. A third-party plugin never edits Jarvis's locales.

## Consequences

- **Every plugin author writes a phrase per supported language.** For the repository's plugins, a test checks every language of `locales/`. Other plugins fall back to English.
- **The prompt changes when plugins change.** The evaluation suites build it the same way as `jarvis talk`, and a case can leave plugins out (`without_plugins`).
- **The phrase is per plugin, while `policy` decides per tool.** The phrase must stay true for any allowed subset of the plugin's tools. Otherwise capabilities become per category (M3).
- **Adding a calling or messaging plugin needs a new measurement.** The refusal examples ("ni appeler…") then sit next to "tu peux … appeler".
- **Once tools are selected per turn (M2), the list must cover every allowed tool, not the first eight.** Otherwise Jarvis would not know of abilities it can use.
- **Guards follow the same rule.** When the tool of a claimed action is not offered to the person, Jarvis says it cannot do that (`tool.unavailable`), and does not offer what is missing.

## Follow-up

- 2026-12-10 (M2-01): tools are chosen per turn by similarity. The prompt names every plugin with a tool `policy` allows, whether or not a turn offers it, and the claim guard calls a tool unavailable only when `policy` does not allow it.
- 2026-12-16 (M3-04): the tools offered are the same whoever speaks (ADR 0004, amendment of that date), so the prompt names every plugin with a tool some role may use: the same phrases for everyone. Whether this speaker may use it is `policy`'s decision at the call.
- 2026-12-23 (M3-05): a cell a parent changes with `jarvis permission set` changes which tools are offered at the next turn, but the phrases are written into the system prompt at start-up: a category closed for every role, or opened for one member, makes the phrases and the offer disagree until Jarvis restarts. Accepted for now, as rebuilding the prompt costs a cache miss (about +380 ms) once per change; the README says to restart after such a change.
