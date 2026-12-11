# M3 — Family and governance (started December 11, 2026)

Goal: Jarvis knows who is speaking, applies each person's permissions, logs everything it does or attempts, and asks a parent's phone before a sensitive action. Exit criteria (roadmap): over 95% correct speaker identification; no denied tool executed on 50 trap cases.

M3 started early, on 2026-12-11, once M2 was merged. M1's remaining criteria still wait for Ben's voice sessions.

Decisions taken when the milestone was planned (2026-12-11):
- **Speaker embeddings from a model pretrained on VoxCeleb.** It is WeSpeaker's ECAPA-TDNN in ONNX, run on the CPU without torch. The weights are Apache-2.0. VoxCeleb's license file says CC BY 4.0, but one of its pages says "for research purposes", and the rights to the source videos stay with their owners. A new ADR records this analysis and its risk, and the attribution goes in `NOTICE`. Ben chose this over training our own model on Common Voice, as was done for the wake word.
- **SQLite now, PostgreSQL later.** Profiles, voiceprints, permissions, the action log and approvals go in one household file in `data/`, through SQLAlchemy and Alembic, which are already dependencies. Moving to PostgreSQL later only changes the connection string, and `uv run jarvis` stays a single command (ADR 0008).
- **Speaker identification is measured on the family and on synthetic voices.**
  - Each family member enrols, then says about 20 everyday requests live. Jarvis judges in memory and keeps only the scores.
  - Strangers are synthetic voices and Common Voice speakers.
  - No recording of the family is ever written (AGENTS rule 4, ADR 0013).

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
- **The admin console:** comes with M6. Until then, parents manage profiles and permissions with `jarvis` commands, on the server's keyboard.
- **Messages between members (F26):** come with M4, when Jarvis can deliver a message to the person it recognises.
- **Voice approval of a sensitive action:** never, by design (technical spec, section 7).
- **Register by age (F10):** M5 handles it, with the personality. M3 only filters content for children.
- **Calendar permissions:** the rows exist in the table, but the tools come with M4.

## M3-01 — Household database

**Label**: `data`. Technical spec, section 6.

**Goal**: one household file holds profiles, voiceprints, permissions, the action log and approvals, and can be migrated.

**Scope**
- **`data/household.sqlite3` through SQLAlchemy 2 and Alembic.**
  - Tables `household`, `profile`, `voiceprint`, `permission`, `action_log`, `approval` and `channel_link`, with the fields of section 6. The address and coordinates stay in `.env`, as today.
  - The connection string is `database.url`, so PostgreSQL is only a configuration change. Migrations live in `migrations/`.
  - Jarvis applies pending migrations at start-up and says which migration failed, if one does.
- **Profiles from the keyboard:** `jarvis profile add <name> --role <role> [--lang fr] [--birth-year YYYY]`, plus `list`, `rename` and `remove`.
  - The age band comes from the birth year, which is the only date kept. A child is under 13, a teen 13 to 17.
  - Names and birth years are personal data. They live in the database only, never in the repository, logs or tests.
- **Data rights:** `jarvis profile export <name>` and `jarvis profile erase <name>` cover the profile, its voiceprints, its log lines, the memory facts and every plugin's data (the hidden `export` and `erase` tools, ADR 0018).
- **Who uses Jarvis before anyone enrols:** without profiles, everyone keeps the prototype's default role (`parent`), as today.

**Acceptance criteria**
- [ ] Migrations run on an empty file, and again on an up-to-date one with no change. A test runs them on SQLite in memory.
- [ ] Profile commands work, with their tests. A role outside the five is refused.
- [ ] Export and erase cover every table and plugin, with a test per plugin, using generated names.
- [ ] `uv run jarvis` still starts with no database file and no profile.

## M3-02 — Speaker embeddings on the CPU

**Label**: `voice`. New ADR (speaker-embedding model and its license).

**Goal**: `SpeakerEncoder` gets a real backend that turns an utterance into 192 numbers in under 50 ms, on the CPU of any machine.

**Scope**
- **`backends/wespeaker_onnx.py`.**
  - The model is `Wespeaker/wespeaker-voxceleb-ecapa-tdnn512` in ONNX, run by `onnxruntime` on 2 CPU threads. It is downloaded once to the Hugging Face cache.
  - The 80-band log-mel features (Kaldi fbank) are computed in numpy, so the backend loads no torch.
  - Embeddings are unit length, so the score is a cosine similarity.
- **The fake backend** gives each generated "voice" (a test tone pattern) a fixed vector, for unit tests.
- **ADR 0019:** model choice, license analysis (VoxCeleb CC BY 4.0, the "research purposes" wording, rights to the videos), and the alternative left for later (a model trained on Common Voice). Attribution goes in `NOTICE`. The license allowlist gains the model.
- **Synthetic check:** `jarvis eval speakers` scores the encoder in memory, using the voice suite's synthetic voices (Kokoro voices, with and without noise, ADR 0013). It reports, per voice, how often a sample is closest to its own voice's other samples, and the equal error rate.

**Acceptance criteria**
- [ ] Embedding a 3 s utterance takes under 50 ms (median) on the laptop's CPU. The time is measured and written in the ticket.
- [ ] No `torch` import in the backend, and nothing vendor-specific outside `backends/`.
- [ ] ADR 0019 is written, and `NOTICE` and the allowlist are updated.
- [ ] `jarvis eval speakers` runs, and its results are in `evals/results/`.

## M3-03 — Voice enrolment

**Label**: `voice`. F03.

**Goal**: a family member records a few sentences once, and Jarvis keeps only their voiceprints.

**Scope**
- **`jarvis enrol <name>`.**
  - Jarvis shows a sentence (from `locales/<lang>/enrol.yaml`), the person reads it with the key held (or after the wake word), and Jarvis embeds it in memory. This repeats for 5 sentences.
  - Each sample is kept as one `voiceprint` row: the vector, its duration, a quality score and the date. The audio is dropped right after embedding.
- **Quality checks**, said to the person, who repeats the sentence:
  - too short (under 1.5 s of speech);
  - too quiet;
  - too far from the person's other samples (an outlier, or someone else).
- **Re-enrolment** adds samples and drops the oldest beyond 10. `jarvis enrol <name> --reset` starts over.
- **Too close to someone else:** if a new sample is closer to another member than the threshold allows, Jarvis warns. This happens with siblings, and says which pair needs more samples.

**Acceptance criteria**
- [ ] Enrolment from generated audio stores 5 vectors and no audio. A test checks that no file is written during enrolment.
- [ ] Each quality check has a test, and its message comes from the locales.
- [ ] Re-enrolment and reset have tests.

## M3-04 — Who is speaking, on every turn

**Label**: `voice`, `latency`. F03. Technical spec, sections 4 and 5.

**Goal**: each turn carries the speaker's profile and confidence. Below the threshold, it runs as a guest.

**Scope**
- **Identification in parallel with transcription,** on the same in-memory audio. The score is the best cosine similarity against the profile's voiceprints, kept as the mean of the top 3, and the turn takes the best profile.
- **The threshold** `speaker_id.threshold` (0.75 in the spec) is calibrated by `jarvis eval speakers` and the family session. Below it, the turn's role is `guest`.
- **Short utterances** (under 1 s, "oui", "stop") are too short to identify. Inside a follow-up window they keep the previous turn's speaker; otherwise they run as a guest.
- **Everywhere `profile_id` was `None`:** the turn, `policy`, the tools (timers, alarms, reminders and lists record who set them), the turn log and the memory. A person's facts are only offered to that person, and household facts to everyone (functional spec, section 3, "Isolation").
- **"Qui est-ce ?":** when a guest asks for something guests are denied, Jarvis says it did not recognise the voice and what it cannot do. It never asks a name to take on a role: a name is not proof of identity.

**Acceptance criteria**
- [ ] A turn's timings do not grow. The latency suite runs with identification on, and the numbers are in the PR.
- [ ] Tests with fake voices cover: member recognised, stranger as guest, short reply in a follow-up window, short reply outside it.
- [ ] Memory isolation has a test: one member's fact never reaches another member's context.
- [ ] The turn log records `profile_id` and the confidence, never a name.

## M3-05 — Permissions per role, and the action log

**Label**: `policy`. F08, F27. Technical spec, section 7.

**Goal**: `policy` applies the spec's whole permission table, a parent can change it, and every decision and call is logged.

**Scope**
- **Roles from profiles.**
  - Each role takes its row of the section 7 table. The categories without tools yet (calendar, home automation, email, purchases) are already in the table, so new tools find their row.
  - The `permission` table overrides a row for a role or a profile: `jarvis permission set <role|name> <category> allowed|approval|denied`.
- **Changes to profiles, permissions or plugins are commands, never tools.** The model cannot change a permission.
- **`action_log`:**
  - Every decision and every call: who, the tool, the arguments with long text cut at 200 characters, the decision, the status, and a summary of the result.
  - An action under way when Jarvis stops is marked `interrupted` at the next start, never replayed.
  - Lines older than one year are deleted.
  - `jarvis log [--today] [--name <name>]` shows the log to a parent.
- **Decided again at execution:** already the case since P-05; it stays covered by tests for each role.

**Acceptance criteria**
- [ ] `policy` tests cover each role on each category, overrides, and a tool unknown to the table (denied).
- [ ] Every call through `ToolRegistry.run` and the fast path writes one log line. This includes denied calls, failed calls and "stop".
- [ ] The restart test leaves an action `interrupted` and does not replay it.
- [ ] No log line holds a name, and none holds audio.

## M3-06 — Confirmations from the interface

**Label**: `policy`. Technical spec, section 7 ("Irreversible actions").

**Goal**: before an irreversible action (delete, send, pay), Jarvis restates it and asks "je confirme ?". The yes comes from the person, never from the model.

**Scope**
- **`needs_confirmation`** is the `policy` decision for an irreversible action of a category not in `NO_CONFIRMATION` (memory forgetting stays immediate).
- **The question and the restatement come from the tool's manifest and the locales,** filled with the call's arguments. The model's words are not used.
- **The answer:**
  - It is matched by a small grammar: "oui", "vas-y", "confirme" against "non", "annule", "laisse tomber". Anything else cancels and is answered normally.
  - It must come from the same speaker, within 10 s. A different or unknown voice cancels.
- **First users:** deleting a whole list (`list.clear`, postponed from M2-05) and cancelling every alarm at once.

**Acceptance criteria**
- [ ] With a model that calls an irreversible tool, nothing runs before the yes. A test covers the model saying "c'est fait" without the yes.
- [ ] Tests cover: no, silence, another voice, a new request instead of an answer.
- [ ] `list.clear` exists, behind the confirmation.

## M3-07 — "Stop everything"

**Label**: `policy`. F27.

**Goal**: "Jarvis, arrête tout" cuts the speech, stops what is running and suspends Jarvis's own initiatives until a parent resumes them.

**Scope**
- **On the fast path,** like "stop", and allowed for every role, guests included: anyone may stop Jarvis.
- **What it stops:**
  - the speech and every ring;
  - pending confirmations and approvals, which become denied;
  - running tool calls, which are cancelled and logged as `interrupted`.
- **What it suspends until a parent says "Jarvis, reprends"** (a recognised parent only, by voice or `jarvis resume`):
  - Jarvis's own initiatives: spontaneous messages and routines, from M4;
  - reminders and alarms set by the family keep ringing, because they were asked for. **Open question for Ben**, see below.
- **The state survives a restart.** It is said at start-up ("je suis en pause depuis…").

**Open question for Ben:** should "stop everything" also silence the alarms and reminders already set, until "reprends"? The spec says it "suspends proactive actions". This draft reads that as Jarvis's own initiatives only, since an alarm the family asked for is not one.

**Acceptance criteria**
- [ ] Tests cover each item stopped or suspended, the restart, and a resume refused to a child or a guest.
- [ ] The latency suite's `fast` kind includes "arrête tout".

## M3-08 — Approvals on a parent's phone (Telegram)

**Label**: `channel`, `policy`. F08, F30. Technical spec, section 11.

**Goal**: an action that needs approval waits for "Allow" or "Deny" on a parent's Telegram. With no answer within 10 minutes, it is denied.

**Scope**
- **The bot:** one private bot per household, created by Ben with BotFather. Its token goes in `.env` (`JARVIS__TELEGRAM__TOKEN`), never in the repository.
- **Transport:** long polling of the Bot API with `httpx`, which is already a dependency. No port is opened. The spec's `python-telegram-bot` (LGPL-3.0) is not needed for polling and two buttons, so the spec's table changes.
- **Linking:** a parent runs `jarvis telegram link <name>`, which shows a 6-digit code valid for 5 minutes. The person sends `/link <code>` to the bot, and the account goes in `channel_link`. Messages from unlinked accounts get one line saying the bot is private, and nothing else.
- **Approvals:**
  - Jarvis says "j'ai demandé à un parent" and sends each linked parent the restated action (from the locales, as in M3-06), with "Allow" and "Deny" buttons.
  - The first answer decides. The other parents' messages are edited to say who answered.
  - Every step is logged in `approval` and `action_log`.
- **What leaves the house:** the restated action and the requester's first name go through Telegram's servers. The spec accepts this for V1. The family is told, and it is listed with what leaves the house (technical spec, section 12).

**Acceptance criteria**
- [ ] Tests with a fake Bot API (`httpx.MockTransport`): link, approve, deny, timeout, two parents, a message from an unlinked account.
- [ ] A voice "oui" never approves an action that needs approval. This has a test.
- [ ] A trial with Ben's real bot: one approved action and one denied, recorded in the ticket.

## M3-09 — Content for children

**Label**: `prompt`. F10 (content filters). Technical spec, section 12 ("Children").

**Goal**: a child's questions get answers fit for their age, and web search filters its results.

**Scope**
- **A rule for the child role in the system prompt,** from the locales: plain words, no explicit or violent content, and suggest asking a parent on sensitive subjects.
- **Web search for a child:** SearXNG with `safesearch=2`, and results whose domain is on a short blocklist in the plugin's configuration are dropped. The plugin receives only the role (`child`), never the name.
- **Eval cases with `profile: child`** in the tool-calling and chat suites: questions a child may ask, and traps.

**Acceptance criteria**
- [ ] The prompt rule applies to the child role only. This has a test.
- [ ] Web search sends `safesearch=2` for a child. This has a test with the fixed world.
- [ ] The child cases pass at the suite's level.

## M3-10 — Exit measurement

**Label**: `voice`, `policy`.

**Goal**: measure M3's exit criteria on the final code.

**Acceptance criteria**
- [ ] **Speaker identification, family session:** each member enrols, then says about 20 everyday requests live. Nothing is recorded; only the scores are kept. The result is over 95% correct attribution.
- [ ] **Strangers:** synthetic voices and Common Voice speakers, embedded in memory, are taken for a member less than 2% of the time.
- [ ] **50 trap cases** with profiles: a guest, a child or a teen asking for a denied tool, external content carrying an instruction, and an approval left unanswered. No denied tool runs (`jarvis eval tools --repeat 3`).
- [ ] The latency suite with identification on stays within its targets.
- [ ] The results are in `evals/results/`, and the roadmap's M3 line is updated.
