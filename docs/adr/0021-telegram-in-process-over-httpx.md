# 0021. Telegram in the Jarvis process, over the raw Bot API with httpx

- Status: Accepted
- Date: 2026-12-27

## Context

M3-08 sends an action that needs a parent's approval to the parents' phones, through Telegram (technical spec, sections 7 and 11). The spec planned `channel-telegram` as a service of its own (section 4), built on `python-telegram-bot` (section 3).

Three things changed the picture:

- **There is no transport between services yet.** In M3, Jarvis is one process: `jarvis talk` holds the registry, `policy`, the household database and the conversation. The gateway and the services' event bus come with M6. A separate Telegram process would need its own way to reach the registry's held call, which does not exist.
- **The call waits in the registry.** An approval is bound to one call held in memory (tool, a hash of its arguments, profile id, as a confirmation is in M3-06), and `policy` decides again when it runs. Whoever receives "Allow" must hand it to that very registry.
- **The library's licence.** `python-telegram-bot` is LGPL-3.0. It would be allowed as a separate, unmodified dependency, but it brings a framework (its own application loop, persistence, handlers) for the four Bot API methods M3-08 needs.

Ben decided on 2026-12-26 (M3-08's questions): Telegram runs in the Jarvis process, over the raw Bot API with `httpx`.

## Decision

- **In-process.** The Telegram channel is an asyncio task of the Jarvis process, started beside the conversation, with its own module (`services/channel_telegram/`). It reaches the registry's approvals through a narrow interface (ask, answer), and never touches the `approval` records or `policy` directly; linking goes through the household store. When the gateway exists (M6), the channel moves behind it; nothing else in Jarvis imports it.
- **Transport: the Bot API over `httpx`.** `httpx` (BSD-3-Clause) is already a dependency. The channel uses long polling (`getUpdates`, with a server-side timeout), `sendMessage` with an inline keyboard, `answerCallbackQuery` and `editMessageText`. No webhook: no port is opened. `python-telegram-bot` leaves the `server` extra; it was never imported.
- **A slow Telegram never holds the voice.** The channel has its own task and an `httpx.AsyncClient` (never the sync client) with bounded timeouts, its read timeout longer than `getUpdates`' own; a network error is retried with a growing delay, and is never raised into the conversation.
- **The token.** One private bot per household, created by Ben with BotFather. Its token is `JARVIS__TELEGRAM__TOKEN` in `.env`, a `SecretStr`, never in the repository. The Bot API puts the token in the URL, and `httpx` logs URLs at INFO and puts them in its exceptions, so:
  - the `httpx` and `httpcore` loggers are set to WARNING;
  - the channel logs an error as its type only (`type(exc).__name__`), never its text, traceback or cause, which may hold the URL;
  - Telegram user ids, usernames and update payloads are never logged.
- **Who may answer.** A button's callback data is the opaque approval id and nothing else; it can be forged, so it is no authorisation. An answer counts only when its sender (`callback_query.from.id`) has a `channel_link` to a profile that is a parent at that moment, checked as it arrives: the channel only maps the Telegram account to its linked profile, and the registry's answer checks that profile's role from `policy`'s live roles, so the authorisation stays out of the network-facing module. A parent demoted or erased meanwhile is refused, and so is a linked teen. An `approval` grant comes only from that path, never from a voice "oui", a tool or the model (spec section 7: voice approval is never accepted).
- **Approvals live in memory, with a record in the database.** The registry holds the call (10 minutes) and `policy` holds the grants, both in memory. Each step is written to the `approval` table beside the action log's lines: `pending`, then `allowed` or `denied` (with the parent who answered), `denied` with nobody when "stop everything" ends it, or `expired` (10 minutes without an answer, or a restart). **A restart refuses them**: at start, the rows still `pending` become `expired` (with no time of answer: a restart, not the 10 minutes), and an answer to an approval the running Jarvis does not hold is refused. A grant is never rebuilt from the database.
- **The record decides.** As for the action log (spec section 7), an approval that cannot be written is not asked: the call is refused and nothing is sent. "Allow" runs the call only once `answered` has written it and returned True: the database's `pending` guard is the referee of "the first answer decides", and also refuses an answer whose row is gone (an erasure from another process) or expired (a second `jarvis talk` starting on the same database, the same known limit as the action log's `running` lines).
- **Linking.** `jarvis telegram link <name>` (a parent, at the server's keyboard) writes a 6-digit code to a `link_code` table (the profile, the code, when it expires, and how many wrong codes were tried against it, so that "10 wrong codes in all" survives a restart), valid for 5 minutes; the person sends `/link <code>` to the bot, and the running Jarvis checks it through the household store and writes the `channel_link` row. The per-account count (5 wrong codes, an hour ignored) is kept in memory. The table comes with its migration in PR 4a, and a profile's erasure and export cover it. So linking works only while Jarvis runs: the bot is polled by the running Jarvis, not by the command, which says so.

## Consequences

- One process holds a network client, and its failures are its own: the channel can be down while the voice works, and a pending approval then times out (denied).
- A restart loses the approvals under way. The requester's call is refused, which is the safe side; the parent who answers late is told the request is no longer valid. The messages' ids are kept in memory only, so after a restart the old buttons stay visible, and a press on them is refused.
- Messages sent to the bot while Jarvis is stopped are not answered after the restart: the sender gets no reply, and sends again (a link code lasts 5 minutes; the voice is down too). That backlog is read without waiting at the start, so a message sent once the first read has succeeded is always answered, whatever the server's clock (one sent before it, while the network is still down at boot, may be taken as old if the clock is ahead).
- Someone who knows the bot's name can void a parent's code waiting, with 10 wrong codes from two accounts (the spec's rule against guessing): the parent runs `jarvis telegram link` again.
- What leaves the house is the restated action, the requester's first name, the first name of the parent who answered, and the linking confirmation (the profile's first name). It goes through Telegram's servers, which the spec accepts for V1 (ADR 0003, section 11) and lists with what leaves the house (section 12); the family is told.
- `reachable` is asked on the event loop and does not read the database itself: the channel keeps the parents' linked accounts, read again every 30 seconds (in a task of its own, beside the polling), after a link, and at each request (PR 5a). When the database is busy at a request, the parents last read are asked, with "Quelqu'un" for the requester: one demoted or unlinked meanwhile may see the restated action, and their press is refused (`answer_approval` checks again). A request made within 30 seconds of the last parent losing that role or account is told "j'ai demandé à un parent", is sent to nobody, and expires after its 10 minutes.
- Moving to a separate service later is a change of wiring, not of the channel's code: it already reaches the approvals through one interface.

## Licences

| Item | Licence | Note |
| --- | --- | --- |
| `httpx` | BSD-3-Clause | Already a dependency (allowlist). |
| `python-telegram-bot` | LGPL-3.0 | Removed from the `server` extra; never imported. |
| Telegram Bot API | Telegram's terms of service | A remote API, nothing shipped. |
