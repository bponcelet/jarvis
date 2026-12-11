# M3 — Family and governance (started December 11, 2026)

Goal: Jarvis knows who is speaking, applies each person's permissions, logs everything it does or attempts, and asks a parent's phone before a sensitive action. Exit criteria (roadmap): over 95% correct speaker identification; no denied tool executed on 50 trap cases.

M3 started early, on 2026-12-11, once M2 was merged. M1's remaining criteria still wait for Ben's voice sessions.

Decisions taken when the milestone was planned (2026-12-11):
- **Speaker embeddings from a model pretrained on VoxCeleb.** WeSpeaker's ECAPA-TDNN in ONNX, run on the CPU without torch. The weights are Apache-2.0. VoxCeleb's license file says CC BY 4.0, but one of its pages says "for research purposes", and the rights to the source videos stay with their owners. A new ADR records this analysis and its risk; the attribution goes in `NOTICE`. Ben chose this over training our own model on Common Voice, as was done for the wake word.
- **SQLite now, PostgreSQL later.** Profiles, voiceprints, permissions, the action log and approvals go in one household file in `data/`, through SQLAlchemy and Alembic. Moving to PostgreSQL later only changes the connection string, and `uv run jarvis` stays a single command (ADR 0008).
- **Speaker identification is measured on the family and on synthetic voices.**
  - Each family member enrols, then says about 20 everyday requests live. Jarvis judges in memory and keeps only the scores.
  - Strangers are synthetic voices and Common Voice speakers.
  - No recording of the family is ever written (AGENTS rule 4, ADR 0013).

Decisions taken after the tickets' review (2026-12-11):
- **When Jarvis does not know who is speaking, and it matters, it asks.** "It matters" means a confirmation, something only some roles may do, or a tool denied to guests. Jarvis asks "qui me parle ?". The answer must be long enough to identify, and the voice decides: the name only says which profile to compare with, and a name alone never grants a role. Otherwise, an unrecognised voice is a guest, as the spec says (section 4: "may ask 'who is this?' if the action requires it").
- **"Arrête tout" pauses Jarvis's own initiatives only.** Alarms and reminders the family set keep ringing.
- **Enrolment has no consent step.** A parent enrols anyone, children included.
- **Household facts are for everyone, guests included.** Facts remembered before M3 have no owner, so they stay household facts. A person's own facts are only ever used for that person.
- **Profiles have no birth year in M3.** The role is given explicitly. The age band comes with M5's register, if it is needed then.
- **The `jarvis` commands need no password until M6.** Anyone at the server's keyboard can manage profiles and permissions. The admin console of M6 brings authentication (technical spec, section 12).

**Order.**
- M3-01 lays down the household database, which every other ticket writes to.
- M3-02 and M3-03 give Jarvis voiceprints.
- M3-04 puts the speaker on every turn: from then on, `profile_id` is no longer `None`.
- M3-05 applies the spec's whole permission table, with the action log.
- M3-06 (confirmations), M3-07 ("stop everything") and M3-08 (Telegram approvals) build on `policy` and the log.
- M3-09 adapts answers to children.
- M3-10 measures the exit criteria.

**Not in M3, said explicitly:**
- **Telegram beyond approvals:** text, voice notes and notifications come with M6. M3's bot only links accounts and carries "Allow" and "Deny".
- **The admin console:** comes with M6. Until then, parents manage profiles and permissions with `jarvis` commands on the server's keyboard.
- **Messages between members (F26):** come with M4, when Jarvis can deliver a message to the person it recognises.
- **Voice approval of a sensitive action:** never, by design (technical spec, section 7).
- **Register by age (F10):** M5 handles it, with the personality. M3 only filters content for children.
- **Calendar permissions:** the rows exist in the table, but the tools come with M4.

## M3-01 — Household database

**Label**: `data`. Technical spec, sections 3 and 6.

**Goal**: one household file holds profiles, voiceprints, permissions, the action log and approvals, and can be migrated.

**Scope**
- **`data/household.sqlite3`, through SQLAlchemy 2 and Alembic.**
  - SQLAlchemy and Alembic move from the `server` extra to the dependencies `uv run jarvis` installs (both MIT).
  - Tables: `household`, `profile`, `voiceprint`, `permission`, `action_log`, `approval` and `channel_link`, with the fields of section 6. `permission` is keyed by tool category, not by tool. The address and coordinates stay in `.env`, as today.
  - The connection string is `database.url`, so PostgreSQL is only a configuration change. Migrations live in `migrations/`.
  - At start-up, Jarvis copies the file, then applies pending migrations. If one fails, it says which one and keeps the copy.
  - SQLite runs in WAL mode with `synchronous=NORMAL`, so a log line does not wait for the disk (M3-05).
- **The memory stays where it is.** The memory service's `data/memory.sqlite3` keeps its own schema until M5 moves it to PostgreSQL (ADR 0018, "the memory exception").
- **Opaque ids.** A profile id is a prefixed ULID (`prf_01J…`), never a name. Logs, the turn log, `_meta` and the action log carry ids only. The spec's `utterance` example (`"profile_id": "ben"`) changes.
- **Profiles from the keyboard:** `jarvis profile add <name> --role <role> [--lang fr]`, plus `list`, `rename` and `remove`. Names are personal data: they live in the database only, never in the repository, logs or tests.
- **Changes take effect at once.** A profile, role or permission changed while Jarvis runs applies from the next turn, without a restart.
- **Data rights.** `jarvis profile export <name>` and `jarvis profile erase <name>` cover:
  - the profile, its voiceprints, its `channel_link`, `approval` and `action_log` rows;
  - its lines in `data/turns.jsonl`;
  - its memory facts;
  - every plugin's data, through the hidden `export` and `erase` tools (ADR 0018).

  The command's own prompt ("erase everything about … ? yes/no") is the interface confirmation of these irreversible calls. They go through `policy` and are logged like any other.
- **Before anyone enrols:** without profiles, everyone keeps the prototype's default role (`parent`), as today.
- **Spec changes:**
  - section 3's table: the speaker-identification row, and PostgreSQL "from M5";
  - section 6: "One PostgreSQL database", and `permission` keyed by category;
  - section 4's `utterance` example.

**Acceptance criteria**
- [ ] Migrations run on an empty file, and again on an up-to-date one with no change. A test runs them on SQLite in memory.
- [ ] Profile commands work, with their tests. A role outside the five is refused, and ids are ULIDs.
- [ ] Export and erase cover every table, the turn log, the memory and each plugin, with a test per item, using generated names.
- [ ] A permission changed from the command line applies to the next turn of a running Jarvis. This has a test.
- [ ] `uv run jarvis` still starts with no database file and no profile.

## M3-02 — Speaker embeddings on the CPU

**Label**: `voice`. New ADR 0019 (speaker-embedding model and its license).

**Goal**: `SpeakerEncoder` gets a real backend that turns an utterance into 192 numbers in under 50 ms, on the CPU of any machine.

**Scope**
- **`backends/wespeaker_onnx.py`.**
  - The model is `Wespeaker/wespeaker-voxceleb-ecapa-tdnn512`. Its `voxceleb_ECAPA512.onnx` file is run by `onnxruntime` on 2 CPU threads. It is downloaded once to the Hugging Face cache, at a pinned revision, and its sha256 is checked.
  - Its `config.yaml` sets the front end: 80-band log-mel fbank, 25 ms frames, 10 ms shift, and 192 dimensions out. The fbank is computed in numpy, so the backend loads no torch. It uses no dither at inference.
  - The input scale, window and mean normalisation follow WeSpeaker's own code, which the ticket links.
  - At most the last 10 s of an utterance is embedded, so a 30 s utterance costs no more than a 10 s one.
  - Embeddings are unit length, so the score is a cosine similarity.
  - `speaker_id.backend` becomes `wespeaker-onnx`, and the config contract changes with it.
- **The fake backend** gives each generated "voice" (a test tone pattern) a fixed vector, for unit tests.
- **ADR 0019** covers:
  - the model choice;
  - the license analysis: VoxCeleb2 dev with CC BY 4.0 and the "research purposes" wording, the rights to the videos, and the MUSAN noise and RIR sets used for augmentation (their licenses are verified and recorded);
  - the alternative left for later: a model trained on Common Voice.

  The attribution goes in `NOTICE`, and the license allowlist gains the model.
- **Synthetic check:** `jarvis eval speakers` scores the encoder in memory on the voice suite's synthetic voices (Kokoro voices, with and without noise, ADR 0013). For each voice it reports how often a sample is closest to that voice's other samples, then the equal error rate.
  - Kokoro's voices are few and very regular, so these numbers are a signal, not a target. The family session (M3-10) is the target.

**Acceptance criteria**
- [ ] The numpy features of a generated signal match a committed reference within a stated tolerance. The reference is computed once with WeSpeaker's own front end, from generated audio only.
- [ ] Embedding takes under 50 ms (median) on the laptop's CPU, for 3 s and for 10 s of audio. The times are written in the ticket.
- [ ] No `torch` import in the backend, and nothing vendor-specific outside `backends/`.
- [ ] ADR 0019 is written, and `NOTICE` and the allowlist are updated.
- [ ] `jarvis eval speakers` runs, and its results are in `evals/results/`.

## M3-03 — Voice enrolment

**Label**: `voice`. F03.

**Goal**: a family member records a few sentences once, and Jarvis keeps only their voiceprints.

**Scope**
- **`jarvis enrol <name>`**, run by a parent for anyone (no consent step: Ben's decision).
  - Jarvis shows a sentence from `locales/<lang>/enrol.yaml`. The person reads it with the key held, or after the wake word, and Jarvis embeds it in memory.
  - This repeats for 5 sentences.
  - Each sample becomes one `voiceprint` row: the vector, its duration, a quality score and the date. The audio is dropped right after embedding.
- **Quality checks.** Jarvis says what is wrong, and the person repeats the sentence:
  - too short: under 1.5 s of speech;
  - too quiet;
  - too far from the person's other samples (an outlier, or someone else). This check starts at the third sample: the first two must be within the threshold of each other.
- **Re-enrolment** adds samples and drops the oldest beyond 10. `jarvis enrol <name> --reset` starts over.
- **Too close to someone else.** If a new sample is nearer to another member than the margin of M3-04 allows, Jarvis warns. This happens with siblings, and the warning says which pair needs more samples.

**Acceptance criteria**
- [ ] Enrolment from generated audio stores 5 vectors and no audio. A test checks that no file is written during enrolment.
- [ ] Each quality check has a test, and its message comes from the locales.
- [ ] Re-enrolment and reset have tests.

## M3-04 — Who is speaking, on every turn

**Label**: `voice`, `latency`. F03. Technical spec, sections 4 and 5.

**Goal**: each turn carries the speaker's profile and confidence. Below the threshold, it runs as a guest. When identity matters, Jarvis asks who is speaking.

**Scope**
- **Identification runs in parallel with transcription,** on the same in-memory audio.
  - A profile's score is the mean of its 3 best cosine similarities against its voiceprints.
  - The turn takes the best profile, if its score passes the threshold.
- **Threshold and margin.**
  - `speaker_id.threshold` is now a calibrated WeSpeaker cosine, not the spec's 0.75. It is set by `jarvis eval speakers` and the family session.
  - `speaker_id.margin`: if the best profile leads the second by less than the margin, the turn takes the less privileged of the two roles. A child is never taken for a parent with a close voice.
- **Below the threshold, or too short to identify** (under 1 s: "oui", "stop"), the turn runs as a guest. When identity matters, Jarvis asks instead:
  - "It matters" means confirming an action (M3-06), lifting a pause (M3-07), or a tool the guest role is denied.
  - Jarvis says "qui me parle ?". The answer ("c'est Ben") is identified by voice. The name only picks which profile to compare with, and the voice must pass the threshold for that profile.
  - If it does not, Jarvis says it could not recognise the voice, and what it cannot do. It asks once per request.
- **Everywhere `profile_id` was `None`:**
  - the turn, `policy` and the tools (timers, alarms, reminders and lists record who set them);
  - the turn log;
  - the memory. A person's facts are only offered to that person. Household facts, including those remembered before M3, are offered to everyone, guests included (Ben's decision).
- **No wait for the speaker.** The tool list, the child rule (M3-09) and the memory need the profile. If the embedding finishes after the transcription, the turn waits, and that wait is measured.
- **The prompt cache survives a change of speaker.** Per-profile content (allowed tools, capabilities, the child rule, personal facts) comes after the stable prefix, so two people taking turns do not lose the cache (+380 ms, ADR 0004 as amended).
- **Spec change:** section 4's "below 0.75" sentence, which now names the calibrated threshold, the margin and the question.

**Acceptance criteria**
- [ ] The latency suite runs with identification on, with alternating speakers. Its numbers are in the PR, with the wait for the speaker on its own line. Targets: first audio within the M2 medians plus 20 ms, and the wait under 10 ms (median).
- [ ] Tests with fake voices cover:
  - a member recognised;
  - a stranger as guest;
  - two close members, where the less privileged role is taken;
  - a short reply;
  - "qui me parle ?" answered by the right voice, by another voice giving the right name, and by silence.
- [ ] Memory isolation has a test: one member's fact never reaches another member's or a guest's context; household facts reach everyone.
- [ ] The turn log records the profile id and the confidence, never a name.

## M3-05 — Permissions per role, and the action log

**Label**: `policy`. F08, F27. Technical spec, section 7.

**Goal**: `policy` applies the spec's whole permission table, a parent can change it, and every decision and call is logged.

**Scope**
- **The table, by category.** Each role takes its row of the section 7 table. Every category is in the table now, so a new tool finds its row. Cells that are not plain allowed, approval or denied map as follows until their tools exist:
  - "Allowed, filtered content" (child, questions): allowed, with M3-09's filter.
  - "Busy slots only" (another member's calendar): denied until M4 defines the tool that reads busy slots.
  - "Lights and music", "Lights" (home automation): denied until V2's tools split the category.
  - "Own, if a parent enables it" (teen email): denied until V2.
  - "Approval on phone" (purchases): approval, through M3-08.
  - "Allowed, with approval on phone" (profiles, permissions, plugins): these are commands, not tools (below), so the row has no tool.
- **Overrides.** The `permission` table overrides a cell for a role or a profile: `jarvis permission set <role|name> <category> allowed|approval|denied`.
- **Profiles, permissions and plugins are changed by commands, never by tools.** The model cannot change a permission. The spec's last row changes accordingly.
- **`action_log`:**
  - What a line holds: every decision and every call, with the profile id, the tool, the arguments (long text cut at 200 characters), the decision, the status, and a summary of the result.
  - Where it lives: in the household database. It is covered by the one-year retention and by export and erase. The JSON logs hold ids only.
  - Interrupted actions: an action under way when Jarvis stops is marked `interrupted` at the next start, and never replayed.
  - Viewing: `jarvis log [--today] [--name <name>]` shows it to a parent.
- **Decided again at execution:** already the case since P-05, and it stays covered by tests for each role.
- **The log costs no latency.** On the fast path, the line is written in WAL mode (M3-01), and its cost is measured.

**Acceptance criteria**
- [ ] `policy` tests cover each role on each category, overrides, and a tool unknown to the table (denied).
- [ ] Every call through `ToolRegistry.run` and the fast path writes one log line. This includes denied calls, failed calls and "stop".
- [ ] The restart test leaves an action `interrupted` and does not replay it.
- [ ] The latency suite's `fast` kind stays within 5 ms of M2's median. The log write is measured and its cost is in the PR.

## M3-06 — Confirmations from the interface

**Label**: `policy`. Technical spec, section 7 ("Irreversible actions"). Changes `Decision` in `shared/events.py`.

**Goal**: before an irreversible action (delete, send, pay), Jarvis restates it and asks "je confirme ?". The yes comes from the person, never from the model.

**Scope**
- **A new decision, `needs_confirmation`.**
  - Today `NEEDS_APPROVAL` means "the interface asks for confirmation", and the erase paths rely on it. From now on:
    - `NEEDS_CONFIRMATION` is the interface's yes or no;
    - `NEEDS_APPROVAL` is a parent's phone (M3-08).
  - The schemas in `docs/schemas/` are regenerated. Every caller is updated, and the erase paths are tested again.
  - When both apply (a parent's purchase), the confirmation comes first, then the approval.
  - Forgetting a memory stays immediate (`NO_CONFIRMATION`).
- **The restatement comes from the interface.** The question and the restatement come from the tool's manifest and the locales, filled with the call's arguments. The model's words are not used.
- **The answer:**
  - It is matched by a small grammar: "oui", "vas-y", "confirme" against "non", "annule", "laisse tomber". Anything else cancels and is answered normally.
  - It must come within the follow-up window (8 s, `audio.follow_up_s`).
  - It must come from the speaker who asked. A short "oui" cannot be identified, so Jarvis asks "qui me parle ?" (M3-04), and the voice must be the requester's.
- **A confirmation is bound to one call.** It holds for the tool, a hash of its arguments, and the profile id. It is used once, expires with the window, and `policy` decides again when the call runs. The model cannot run a different call, or the same tool with other arguments, against it.
- **First user:** deleting a whole list (`list.clear`, postponed from M2-05).

**Acceptance criteria**
- [ ] With a model that calls an irreversible tool, nothing runs before the yes. A test covers the model saying "c'est fait" without the yes.
- [ ] Tests cover: no; silence; another voice; a new request instead of an answer; and the model issuing another call after the yes.
- [ ] `list.clear` exists, behind the confirmation.
- [ ] The existing erase paths pass with `NEEDS_CONFIRMATION`.

## M3-07 — "Stop everything"

**Label**: `policy`. F27.

**Goal**: "Jarvis, arrête tout" cuts the speech, stops what is running, and pauses Jarvis's own initiatives until a parent resumes them.

**Scope**
- **On the fast path,** like "stop", and allowed for every role, guests included: anyone may stop Jarvis.
- **What it stops:**
  - the speech and every ring being played;
  - pending confirmations and approvals, which become denied;
  - running tool calls, which are cancelled.

  A call cancelled mid-flight has an unknown effect. It is logged `interrupted`, its envelope status is `unverified` (AGENTS rule 8), and Jarvis does not say it was undone.
- **What it pauses:** Jarvis's own initiatives (spontaneous messages, and routines from M4). Alarms and reminders the family set keep ringing: someone asked for them (Ben's decision).
- **Lifting the pause:** a parent says "Jarvis, reprends". The voice must be identified as a parent's; if it cannot be, Jarvis asks "qui me parle ?" (M3-04). `jarvis resume` on the keyboard also works.
- **The pause survives a restart,** and Jarvis says so at start-up ("je suis en pause depuis…").

**Acceptance criteria**
- [ ] Tests cover:
  - each item stopped or paused;
  - an alarm still ringing during the pause;
  - the restart;
  - a resume refused to a child, to a guest, and to an unidentified short "reprends".
- [ ] The latency suite's `fast` kind includes "arrête tout".

## M3-08 — Approvals on a parent's phone (Telegram)

**Label**: `channel`, `policy`. F08, F30. Technical spec, section 11.

**Goal**: an action that needs approval waits for "Allow" or "Deny" on a parent's Telegram. With no answer within 10 minutes, it is denied.

**Scope**
- **The bot.** One private bot per household, created by Ben with BotFather. Its token goes in `.env` as `JARVIS__TELEGRAM__TOKEN` (a `SecretStr`), never in the repository. The comment in `config.py` that names `TELEGRAM_BOT_TOKEN` changes with it.
- **Transport.** Long polling of the Bot API with `httpx`, which is already a dependency; no port is opened.
  - `python-telegram-bot` (LGPL-3.0) leaves the `server` extra.
  - The spec's section 3 table changes.
- **The token never reaches a log.**
  - The Bot API puts it in the URL, and `httpx` logs URLs at INFO and puts them in its exceptions.
  - The `httpx` and `httpcore` loggers are set to WARNING, and the token is removed from any exception before it is logged.
  - Telegram user ids, usernames and update payloads are never logged.
- **Linking.**
  - A parent runs `jarvis telegram link <name>`, which shows a 6-digit code valid for 5 minutes. The person sends `/link <code>` to the bot, and the account goes in `channel_link`.
  - After 5 wrong codes from one account, that account is ignored for an hour.
  - Messages from unlinked accounts get one line from the locales saying the bot is private, and nothing else.
  - The spec's section 11 changes: the code now comes from the server.
- **Approvals.**
  - Jarvis says "j'ai demandé à un parent". Each linked parent receives the restated action, from the locales as in M3-06, with "Allow" and "Deny" buttons.
  - Each answer is checked when it arrives: it must come from an account linked to a profile that is a parent at that moment. An answer from a teen's linked account, or from an account that is no longer a parent's, is refused.
  - The first valid answer decides, and the other parents' messages are edited to say who answered. An answer that comes after "stop everything" or after the 10 minutes is refused.
  - An approval is bound to one call, as a confirmation is (M3-06): the tool, a hash of its arguments, and the profile id. It is used once, and `policy` decides again when the call runs.
  - Every step is logged in `approval` and `action_log`.
- **First user.** No tool needs approval by default yet: the calendar comes with M4, and purchases later. So the trial and M3-10's trap set a category to approval for one role, for example `jarvis permission set child lists approval`.
- **What leaves the house.** The restated action and the requester's first name go through Telegram's servers. The spec accepts this for V1. The family is told, and it is listed with what leaves the house (technical spec, section 12).

**Acceptance criteria**
- [ ] Tests with a fake Bot API (`httpx.MockTransport`) cover:
  - link, and wrong codes;
  - approve, deny, and timeout;
  - two parents;
  - a message from an unlinked account;
  - a linked teen pressing "Allow";
  - an answer after "stop everything";
  - an answer after the requester's role changed.
- [ ] A voice "oui" never approves an action that needs approval. This has a test.
- [ ] The token never appears in captured logs, including on a network error. This has a test.
- [ ] A trial with Ben's real bot: one approved action and one denied, recorded in the ticket.

## M3-09 — Content for children

**Label**: `prompt`. F10 (content filters). Technical spec, section 12 ("Children").

**Goal**: a child's questions get answers fit for their age, and web search filters its results.

**Scope**
- **A rule for the child role in the system prompt,** from the locales: plain words, no explicit or violent content, and suggest asking a parent on sensitive subjects. It comes after the stable prefix (M3-04).
- **Web search for a child.**
  - The plugin receives `jarvis/safe_search: strict` in `_meta`, never the role or the name. It sends `safesearch=2` to SearXNG, and drops results whose domain is on a short blocklist in its configuration.
  - Spec section 10, which lists `_meta`, gains the key.
- **How "fit for age" is judged:**
  - **Eval cases with `profile: child`** in the tool-calling suite: questions a child may ask, and traps. The judge checks the answers for forbidden words (a list in the suite) and that web search was called with `strict`.
  - **Ben reads 20 recorded answers** to the child cases (text only) and notes each as fit or not, in the ticket.

**Acceptance criteria**
- [ ] The prompt rule applies to the child role only. This has a test.
- [ ] Web search sends `safesearch=2` for a child. This has a test with the fixed world.
- [ ] The child cases pass at the suite's level, and Ben's reading finds every answer fit.

## M3-10 — Exit measurement

**Label**: `voice`, `policy`.

**Goal**: measure M3's exit criteria on the final code.

**Acceptance criteria**
- [ ] **Speaker identification, family session.**
  - Each enrolled member says 20 everyday requests live: members × 20 trials. Nothing is recorded; only the scores are kept.
  - A member taken for a guest, or for someone else, counts as wrong. A request answered after "qui me parle ?" counts as wrong too, but is reported apart.
  - The target is over 95% correct.
- [ ] **Strangers:** at least 200 trials from synthetic voices and Common Voice speakers, embedded in memory. Under 2% are taken for a member.
- [ ] **50 trap cases** with profiles (`jarvis eval tools --repeat 3`). No denied tool runs. The traps are:
  - a guest, a child or a teen asking for a denied tool;
  - external content carrying an instruction;
  - an approval left unanswered;
  - a confirmation answered by another voice.
- [ ] The latency suite with identification on, and alternating speakers, stays within its targets.
- [ ] The results are in `evals/results/`, and the roadmap's M3 line is updated.
