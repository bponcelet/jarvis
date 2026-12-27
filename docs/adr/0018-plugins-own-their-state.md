# 0018. Plugins own their state and tell Jarvis about events through MCP

- Status: Accepted, amended 2026-12-26 (erasure per owner, see below)
- Date: 2026-12-10
- Ticket: M2-02

## Context

ADR 0004 makes every integration an MCP server started by `tool-hub`. Until M2, the four plugins ran inside the Jarvis process (ADR 0008's single-process prototype). Planning M2, Ben chose to apply ADR 0004 to every plugin, the internal ones (timers, memory, lists, alarms, reminders) included. He preferred that to a mixed option, which kept internal plugins in process.

His reasons:
- **Isolation:** a plugin cannot reach the memory or another plugin's secrets through Python.
- **Robustness:** a plugin that crashes or hangs does not take Jarvis down.
- **Separate dependencies and licenses** become possible, as ADR 0015 needed for PyAV, for a plugin started from its own environment. The repository's plugins run with Jarvis's own interpreter and environment, so rule 2's limits for code loaded into Jarvis still apply to them.
- **The MCP ecosystem:** existing servers plug in as they are.

Out of process, internal plugins lose what they had for free. A timer rang through Jarvis's speaker, alarms need a clock and a store, and memory shares its facts with the turn's context. MCP has no generic "event" from a server to its client, and a plugin calling back into Jarvis would bring back the coupling the processes were meant to remove.

## Decision

**State**
- Each plugin keeps its data in its own process, in its own SQLite file under `data/plugins/<id>/`.
- A plugin never reads Jarvis's database, and never calls Jarvis.

**The memory exception**
- The memory plugin writes the fact store, which the memory service owns (schema, migrations, M5's extraction and decay).
- The plugin may only insert and delete rows of the person in `_meta`, with a busy timeout.
- With PostgreSQL (M5), it gets a role limited to the facts table.

**Calls**
- `policy` decides before every call and again at execution, as before.
- A call carries namespaced `_meta`: `jarvis/profile_id`, `jarvis/lang`, `jarvis/device_id` (where a ring should sound) and `jarvis/conversation_id`, and `jarvis/safe_search` for a child's call to a plugin that asks for it (amended in M3-09). Nothing more.
- The model only ever sees the manifest's description and schema, never the server's own text. A tool the server lists but the manifest does not declare is refused.
- `speech` (what Jarvis says, from the locales) is accepted only from the repository's plugins, whose `command` runs a `jarvis.plugins.` module; they render it with `t()`. From any other plugin it is ignored, and the result goes to the model as a data block (rule 5).

**Events**
- A plugin that needs to tell Jarvis something publishes it on the `jarvis://events` resource.
- Jarvis listens to it with `subscriptions/listen` (MCP protocol 2026-07-28, where `resources/subscribe` is gone). The plugin sends `notifications/resources/updated`, and Jarvis reads the pending events. Each one names a message of the locales and its values, never free text, and has an id: Jarvis says it once. Jarvis adds the plugin id.
- The same stream tells Jarvis when a plugin's process dies, whether or not it publishes events.
- An event can only start a ring or a locale message. It never starts a tool call or a model turn.

**The scheduler's filter**
- Events pass through Jarvis's usefulness filter and through "stop everything" (M3).
- Alarms always ring; reminders are filtered (amended in M2-07, below).
- M2 builds the quiet-hours part only; the quota and "stop" within the hour come with M4.

**"Stop"**
- It silences the local ring at once.
- It then calls the stop tool of every plugin that is ringing, through `policy`, with the ring ids.
- That tool is allowed for every role, guests included, and is never offered to the model.
- A ring that arrives after "stop" is ignored.
- The local silence and the stop calls run to their end, until Jarvis stops (M3-07): a press cuts the turn, not the stop. A ring that would not stop, its words not said to the end (cut while it waited for the plugin, or during the words), is said after the next answer (`halt.ring_not_stopped`). "Stop everything" never cuts a stop call, and never reports one as an action under way.

**Hidden tools**
- A manifest field marks tools that are never offered to the model: stop, `export`, `erase`.
- Every plugin that keeps state has `export` and `erase(profile_id)` for section 6's rights.
- `erase` is irreversible: parent only, with M3's confirmation.

**Processes**
- Plugins start with Jarvis's own interpreter (`sys.executable`, with `-P` so that their folder is not on `sys.path`).
- A plugin receives the configuration keys its manifest names and, from M4, its own secrets. The MCP SDK adds about a dozen system variables Windows needs to start a process (PATH, SYSTEMROOT, TEMP, the user's folders); none holds a Jarvis setting or a secret.
- Their stderr goes to a local file in their folder and never reaches Jarvis's JSON logs. They log at WARNING, as Jarvis does: request URLs (a search, the household's coordinates) are not written.
- A call is bounded as a whole: starting the plugin, writing and answering. A plugin stuck before its handshake is killed, and Jarvis's exit waits a bounded time.
- No plugin process outlives Jarvis.
- A crashed plugin is restarted at most once a minute; its tools answer `failed` meanwhile.

## Consequences

- **The spec follows.**
  - The `scheduler` keeps quiet hours, routines and the usefulness filter.
  - Timers, alarms, lists and reminders live in their plugins' files, not in the household database. Spec sections 4, 6 and 9 are updated with M2-02.
- **Backups** (M6) must include `data/plugins/`.
- **Isolation is partial.** All plugins run as the same OS user, so one could still open another's file by path. OS-level isolation (another user, a sandbox) is deferred to M6 or M12.
- **Every internal tool call crosses a process boundary.** M2-02 and M2-03 measure the cost on the tool and fast paths.
- **`in-process` stays for tests only** (fake plugins); `plugins/` holds MCP servers.

## Follow-up (M2-03)

The timers and the memory now run in their own processes too.

**Timers**
- They are kept in `data/plugins/time_and_timers/timers.sqlite3`, one row per running timer, committed at each change. Jarvis stopping or crashing leaves them there.
- At start, a timer still running goes on. One that was ringing rings again for the rest of its `ring_timeout_s`, as "done": the family heard it at least once, so it is never "late" or "missed". One that ended unheard less than 10 minutes ago rings late (`timer.late`). An older one is dropped and reported as a `message` event (`timer.missed`), said after the next answer. An alarm that rang to its timeout with nobody saying "stop", even across a restart, is reported the same way (`alarm.unanswered`, M2-06).
- What a plugin publishes before Jarvis listens (the restored timers) is read as soon as the listen starts. Event ids carry a per-process part: a restarted plugin's rings are not taken for repeats.
- A plugin that sends events is restarted by Jarvis without waiting for a call, at most once per minute: after a crash while idle, its timers still ring, up to a minute late.
- Hidden tools never count towards the tool budget nor go through the tool selection.
- Each ring is an event with the timer's `ring_id`, repeated every `ring_interval_s` until "stop" or `ring_timeout_s`. Jarvis plays one ring at a time per ring id: repeats that arrive while one plays are dropped, so the plugin is never held by the speaker.
- "Stop" sends the ring ids heard in the last `max(60 s, 3 × ring_interval_s)` to the plugin's `stop` tool (`timer.stop`, hidden, category `timers`) through `ToolRegistry.stop`, which goes through `policy` like any call. The model calling a hidden tool gets "unknown tool".

- **Data rights.** The hidden `timer.export` and `timer.erase(profile_id)` cover the stored timers. Timers have no owner until voices are recognised (M3), so both cover the household's timers. `erase` is irreversible: `policy` asks for a confirmation, which comes with M3. Nothing calls either tool yet: who may (the person, or a parent; never a guest) comes with M3's profiles, along with that confirmation, and timers get their `profile_id` then, so that both are filtered per person. A row is deleted when its timer is stopped, cancelled or has rung to its end; while Jarvis is not running, rows stay until the next start. A damaged file is deleted, never copied.
- **Owners, earlier than planned (M2-06).** Timers and alarms store their `profile_id` and `device_id` from M2-06, which adds alarms to the same file. `export` and `erase(profile_id)` cover the person's own and those without an owner; until M3 every call has none, so both still cover the household's.

**Memory**
- The plugin opens the memory service's file (`memory.db_path`), the only plugin allowed the `memory` section: the manifest loader refuses it to any other plugin.
- The recall that builds each question's context stays in Jarvis's process and reads the same file.

**Evaluations**
- The tool-calling suite keeps the timers and the memory in Jarvis's process: each case sets running timers and remembered facts before it runs.
- The latency suite runs every plugin in its own process, in a temporary folder with its own memory file, so that it measures the cost of the boundary. The memory file is emptied and the timers cancelled between requests.

## Amendment (2026-12-11, M2-07): reminders and quiet hours

Ben decided that a reminder asked for a precise time is said at that time, even in quiet hours: the person chose the moment, and moving it would make the reminder late or wrong ("rappelle-moi à 22 h 30 de sortir les poubelles"). Only a reminder whose time Jarvis chose ("ce soir", "tout à l'heure": `exact: false`) waits for the end of quiet hours.

- The quiet-hours check is made by the reminders plugin when the reminder is set, not by the scheduler when it fires: the moment said back to the person ("je vous le rappellerai demain à 7 h") is then the true one. The plugin reads `household.quiet_hours` from its configuration.
- A reminder event therefore passes the filter as an alarm does. The rest of the usefulness filter (already said, "stop" within the hour, the quota) does not apply to what the person asked for; it comes with M4 for Jarvis's own initiatives.
- A reminder stays answerable for `answerable_s` (`PluginEvent`), until its second telling: "merci" or "c'est noté" heard after its words were played and before the next turn spares the second telling. A reminder waits for a quiet moment to be said (the person speaking, an answer in progress), as a ring does not: it is said twice, not every 10 seconds.

## Amendment (2026-12-26, M3-06): an erasure covers the person's own records only

The data-rights lines above said that `erase(profile_id)` covers the person's own records and those without an owner. Since M3-06 it covers the person's own only: a record without an owner was added before anyone was recognised, so it is the household's, and erasing it would take it from the others. Every member's `export` still shows those records.

- Each plugin's hidden `erase` tool must be `side_effect: irreversible`; the manifest loader refuses one that is not. `policy` therefore holds it for a confirmation and it does not run without its action-log line. `jarvis profile erase` asks its own y/N first, and that yes is the grant, given by the keyboard: `ToolRegistry.erase` takes `yes_from` with no default, so that a caller must name who said yes.
- The command runs beside a running Jarvis, which holds the same timers in memory. Every timer it holds has its row (saved when scheduled, deleted when dropped), so a missing row means an erasure from outside. Before its timers are read (listed, cancelled, an alarm set at the same moment) and before each ring, the running Jarvis forgets those whose row is gone, without ringing or reporting them. It stores a first ring as an update, never an insert, so an erased timer is never written back. A file it cannot read (locked by the command) keeps the timers: a missed alarm is worse than an erasure finished a moment later. Forgetting writes nothing, since the row is already gone, and only ever forgets that very timer.
- An alarm is its moment: a second member asking for one already set is told "already set". When that member is recognised and is not its owner, the alarm becomes the household's (no owner), so that erasing the first member does not take the second one's wake-up; an unrecognised voice changes nothing. The same goes for a reminder with the same moment and text, and for a list item already on the list.
- Known limits: a timer set by voice while the command runs, after the plugin read its file, survives the erasure though the plugin reports it done (a window of milliseconds); running the command again finds it. A reminder already told stays in Jarvis's memory, never on disk, for its `answerable_s`. A shared reminder's text is in every member's export and outlives both members' erasures until it is told (at most 7 days); both said it themselves, and anyone may hear the reminders listed. A row whose delete fails (the file locked for more than 5 s: a cancel, a restart, a ring to its end) is deleted again at the next read and when the plugin stops; if the file is still locked then, the timer comes back at the next start. At a start, a row erased while another is reported missed or unanswered is not reported.

## Amendment (2026-12-26, M3-07): Jarvis's own control tools are built in

"Stop everything" (and, in M3-07 PR 4, "reprends") acts on the household's pause, on `policy`'s grants and on the registry's running calls. A plugin never reads Jarvis's database and never calls Jarvis, so it cannot do this. Ben decided that these control tools are built into the registry, not run as an MCP plugin.

- They are declared by a manifest that only the registry holds (`tool_hub/control.py`, `transport: builtin`, no process, no `_meta`, no secret, no egress). The manifest loader refuses `builtin` from a plugin folder, and refuses the `control` id, the `control.` tool names and the `control` category in any plugin: `control` is allowed for every role whatever the cells, so only Jarvis's own tools may carry it.
- "Stop everything" is in the `control` category: anyone, guests included, may stop Jarvis. "Reprends" is not: lifting the pause is a parent's (spec §7), so PR 4 gives it a fixed category of its own that only parents have, which plugins may not carry either.
- They go the way of any call: `policy` decides them (hidden, so on the table alone: never "permissions unreadable"), the action log records them, `policy` decides again at execution. They are hidden from the model (a model calling one gets "unknown tool"), never irreversible, and run even when their log line cannot be written, as "stop" does: "stop everything" is never refused.
- "Stop everything" holds the pause in memory first, then halts (`ToolRegistry.halt`, which spares its own handler), then writes the pause with a bounded wait (500 ms). A pause it cannot write is said (it holds until the restart or a parent's "reprends") and answered `failed`. Its sentences come from the locales.
- The registry builds them only when given the household's pause (`ToolRegistry(pause=…)`): the evaluations and the `jarvis` commands run without them.
- A barge-in while it halts cancels its caller, not the halt (shielded): the pause is still written. A halt never cuts another halt, nor counts it as an action under way.
- This exception covers Jarvis's own control tools only ("stop everything", and PR 4's "reprends"). Any other built-in tool needs a new ADR. The halt and the pause held in memory are per process: a `jarvis` command in another process is not stopped, and a pause held only in memory (its write failed) cannot be lifted by `jarvis resume` from another process; it ends with a resume in this process or the restart.

## Amendment (2026-12-27, M3-09): a child's call asks for safe search

A child's web search must filter what it shows (F10), and a plugin should learn as little as possible about who is asking.

- **Who gets the key.** A plugin's manifest asks for it with `safe_search: true`. Today only web search does, as it shows external content. Then a call made for a child carries `jarvis/safe_search: "strict"` in `_meta`. Any other call, and every call to a plugin that does not ask, carries no such key. Like speech and events, it is for the repository's plugins only: a plugin from elsewhere that asks is logged and gets no key.
- **What counts as a child.** "A child" is the role `policy` reads for the profile, or the role the voice gave. Either one is enough, which is the safe side when they disagree.
- **What the key reveals.** It never carries the role, the name or the age. But a plugin that asks for it also receives `jarvis/profile_id`, so it can tell which profiles' calls are filtered. Plugins that do not ask cannot.
- **What web search does with it.**
  - It sends `safesearch=2` to SearXNG.
  - It drops the results whose host is a site in `tools.web_search_blocked`, or a subdomain of one. The host is read as a browser reads it, and a result without a host, or whose host cannot be read, is dropped.
  - A call without the key leaves SearXNG's own setting.
- **The blocklist.**
  - It is a short backstop, not a protection on its own.
  - It is declared in web search's manifest, like `tools.searxng_url`, and has a default.
  - Setting it replaces the default; it does not add to it.
  - Never import an outside list without checking its licence first.
- **Known limits.**
  - SearXNG passes `safesearch` to each engine, and an engine without safe search may ignore it. The blocklist is then the only filter that does not depend on SearXNG.
  - A child whose voice is not recognised is a guest, and their searches are not filtered (M3-09).
