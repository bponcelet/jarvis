# 0017. What Jarvis can do comes from the plugin manifests

- Status: Accepted
- Date: 2026-12-10
- Ticket: M1-15

## Context

In Ben's voice session of 2026-12-10, Jarvis offered "que j'appelle quelqu'un". It cannot call anyone. The system prompt named Jarvis's abilities in fixed text ("la météo, le web, les minuteurs…"), and it only forbade *claiming* an action, not offering one. A plugin removed would still be named; a plugin added, for example calling through Telegram, would not be.

Ben's decision: what Jarvis knows it can do, and offers, must follow the plugins installed and allowed for the person. If no calling or messaging plugin is installed, Jarvis never offers to call or send a message.

## Decision

- **Every plugin manifest has a `capability`.** It gives one short phrase per language, saying what the plugin lets Jarvis do ("donner la météo"). It is required, and is one line of at most 80 characters, without `<` or `>`, because it goes into the system prompt as is.
- **The system prompt lists only these phrases.** It takes the phrases of the plugins that have a tool offered to the model: `policy` allows it, within the tool budget of section 10. The rules name no ability of their own.
- **Nothing outside the list is offered.** Jarvis says it cannot do anything else, and offers no action outside the list. The rules give examples, as refusals qualified by "sans outil pour cela": calling, warning, contacting, sending, ordering, booking. A generic rule alone still leaked offers in 3 of 27 runs.
- **The phrase lives with the plugin.** A plugin brings its own phrase, like its tool descriptions. A third-party plugin never edits Jarvis's locales.

## Consequences

- **Every plugin author writes a phrase per supported language.** For the repository's plugins, a test checks every language of `locales/`. Other plugins fall back to English.
- **The prompt changes when plugins change.** The evaluation suites build it the same way as `jarvis talk`, and a case can leave plugins out (`without_plugins`).
- **The phrase is per plugin, while `policy` decides per tool.** The phrase must stay true for any allowed subset of the plugin's tools. Otherwise capabilities become per category (M3).
- **Adding a calling or messaging plugin needs a new measurement.** The refusal examples ("ni appeler…") then sit next to "tu peux … appeler".
- **Guards follow the same rule.** When the plugin of a claimed action is not loaded, Jarvis says it cannot do that (`tool.unavailable`), and does not offer what is missing.
