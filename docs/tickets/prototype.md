# Usable prototype (target: December 13, 2026)

Goal: Ben talks to Jarvis on the laptop every day, even imperfectly, and every failure feeds the improvement loop ([ADR 0008](../adr/0008-prototype-first.md)).

Constraints: single command `uv run jarvis` on Windows; Ollama installed; no Docker or database required (SQLite); uses the M0 interfaces, events, config and locales so later milestones split it into services without rewriting.

---

**Criteria checked on 2026-12-07** from Ben's sessions of that day, the turn log and the tests:
- latency: 25 answers in `data/turns.jsonl`, first audio median 1.42 s after release (22 under 1.8 s, max 2.8 s for a tool call);
- barge-in, a named timer ringing until "stop", the weather for the household, a fact recalled after a restart and deleted at once: heard in Ben's sessions;
- negative and decimal temperatures: confirmed by Ben after P-04b;
- the envelope, `assistant_name`, the written form kept, the model as configuration, the end-to-end test: unit tests and CI.

Still open: the trial log by voice (not tried yet), the transcription target of P-02b (M1), and a fresh laptop for P-09.

## P-01 — Audio I/O on Windows

**Scope**: microphone capture (16 kHz mono) and playback with `sounddevice`; push-to-talk on a configurable key (default: right Ctrl); device selection in config.

**Acceptance criteria**
- [x] Holding the key records, releasing it ends the utterance.
- [x] `uv run jarvis devices` lists input and output devices.

## P-02 — Transcription backend

**Scope**: `Transcriber` implementation with faster-whisper (`large-v3-turbo`, CUDA, int8); language restricted to `languages` from config; whisper.cpp left for later.

**Acceptance criteria**
- [x] A 5 s French utterance is transcribed in under 300 ms on the RTX 5090 (logged).
  Met back to back with synthesized speech (220–280 ms), not in real use: Ben's voice through `jarvis listen` gave a median of 346–392 ms for natural sentences (about 150 ms for short commands). Taken over by P-02b ([ADR 0009](../adr/0009-incremental-transcription.md)).
- [x] Falls back to CPU with a warning if CUDA is unavailable.

## P-02b — Incremental transcription

**Scope**: transcribe while the person holds the key, so releasing it only leaves a short final pass ([ADR 0009](../adr/0009-incremental-transcription.md)). `Transcriber.open_session(languages)` with `feed`, `partial`, `finish` and `cancel` in `engines.py`; a buffered session for engines without an incremental path (fake, later whisper.cpp); the faster-whisper incremental session, committing text at pauses of 300 ms or more; `jarvis listen` shows the partial text and times the final pass. Commit thresholds and pass interval in config.

**Acceptance criteria**
- [ ] Measured after at least 3 s of idle, the median time from key release to final transcript for 4–6 s French utterances is under 300 ms on the RTX 5090, with `jarvis listen` (Ben's voice) and in a `model` test (logged).
  Model test (SAPI speech with pauses): median 94 ms. Ben's voice: 2–65 ms when text was committed at pauses, but 160–317 ms in fluent speech, where pauses of 0.2–0.3 s are rarely detected (most utterances had 0 commits). P-02c (commits without pauses) was measured and rejected ([ADR 0010](../adr/0010-commit-on-agreement.md)): any final pass over speech costs about 150 ms (encoder on 30 s of padded audio), so fluent speech released at once stays at about 150–230 ms. Closed as is; follow-ups below P-02c.
- [x] No word is lost or repeated at commit points: on French sentences with internal pauses, the incremental transcript matches a single-pass transcription of the same audio (model test).
- [x] `jarvis listen` shows the partial text while the key is held.
- [x] `cancel` stops background passes and drops the audio; silence still gives an empty transcript.

## P-02c — Commit on agreement (rejected)

**Outcome (2026-12-05)**: not implemented. Real Whisper word timestamps touch and split words, so cuts between words broke the text (12.9% word difference, repeated words), and forcing the agreed text as `prefix` saved 0–25 ms. The final pass has a floor of about 150 ms. Measurements in [ADR 0010](../adr/0010-commit-on-agreement.md#rejection-2026-12-05). The criteria below are left as written and unticked.

**Follow-ups (not scheduled)**: start a background pass as soon as the voice filter sees about 200 ms of trailing silence, instead of waiting for the next `pass_interval_s`; with the wake word, run the final pass inside the end-of-utterance silence; compare `float16` with `int8_float16` in the Performance profile.

**Scope**: commit transcribed text where two consecutive background passes agree, not only at pauses ([ADR 0010](../adr/0010-commit-on-agreement.md)). Background passes request word timestamps; the agreed prefix, minus the last `commit_holdback_s` of audio, is committed by cutting at the widest gap between the last agreed words; pause commits keep priority. Config `stt.commit_on_agreement` (true) and `stt.commit_holdback_s` (1.0). Logs give pause commits, agreement commits and the pause lengths seen by the voice filter (numbers only).

**Acceptance criteria**
- [ ] On fluent French speech without pauses (model test: 5–8 s sentences without punctuation, after 3 s of idle), utterances longer than 3 s get at least one commit, and the median final pass is under 150 ms.
- [ ] With Ben's voice (`jarvis listen`, about 15 utterances of 4–8 s spoken fluently, a few seconds apart), the median time from release to final transcript is under 300 ms; P-02b's first criterion is then ticked.
- [ ] No word is lost or repeated at cuts: with and without pauses, the incremental transcript stays within 5% word differences of a single pass (model test).
- [ ] The cost of word timestamps on background passes is measured and reported in the PR.

## P-03 — LLM client

**Scope**: `LLMClient` over the OpenAI-compatible API of Ollama (`base_url` from config), streaming tokens, tool calling.

**Acceptance criteria**
- [x] Streams the first token in under 400 ms for a short prompt on the laptop (logged).
  Gemma 4 26B since M1-04: the tool-calling suite's median to the first piece of the answer, an upper bound of the first token with the full system prompt and the tools, was 282–328 ms in every run from 2026-12-08, except the 441 ms of 2026-12-10T14:53, run with the GPU capped at 33 W (`evals/results/summary.md`, column "First").
- [x] The model name is configuration only; switching models needs no code change.

## P-04 — Speech synthesis with sentence streaming

**Scope**: `Synthesizer` with Kokoro (ONNX), French voice from config; split the LLM stream into sentences and synthesize each as soon as it is complete.

**License**: resolved by [ADR 0011](../adr/0011-espeak-as-a-separate-program.md). espeak-ng runs as a separate program; Jarvis runs the Kokoro ONNX model itself; `kokoro-onnx` and the GPL phonemizer chain are gone, and so are their exceptions. `jarvis talk` is the voice loop: push-to-talk, transcription, LLM, synthesis sentence by sentence, barge-in, per-stage timings.

**Acceptance criteria**
- [x] First audio plays in under 1.8 s after release of the push-to-talk key for a simple question (median over 20 runs).
- [x] Pressing the key during playback stops it (barge-in).

**Measured (2026-12-05, dev laptop, without the microphone)**: from the question sent to the first audio, median 1.1 s, max 1.5 s over 10 questions (Mistral Small 3.2 on Ollama, GPU held at about 88 W). The final transcription pass adds about 150 ms (P-02b). Three changes got there from 1.9 s:
- the model is warmed up when `jarvis talk` starts (the first answer otherwise waits 15 s for Ollama to load it);
- the first sentence is cut at its first comma past 20 characters;
- the system prompt asks for a very short first sentence.

Kokoro runs on the CPU with 8 threads (`tts.cpu_threads`), which is faster than onnxruntime's default of every core on this hybrid processor. A first clause takes about 330 ms with `model_quantized.onnx` and about 450 ms with `model.onnx`. Whisper understands both models equally well, missing 0 of 39 words (`tests/backends/test_kokoro_model.py`), so the quantized model stays the default.

First listening session (Ben, 6 answers with the microphone): first audio median 1.19 s, max 1.31 s. The speech felt slow and choppy. The model pads every piece with about 400 ms of silence on each side, which made gaps of 800 ms between sentences. The padding is now trimmed to a pause that fits the punctuation (80 ms after a comma, 180 ms after a sentence, on top of the fading last syllable). This also brings the first audio about 350 ms earlier. The dev laptop's voice speed is set to 1.1.

## P-04b — Spoken numbers

**Scope**: numbers with a sign, a decimal part or a unit are read as words. In Ben's session, "entre -0,3 et 2,5 °C" was read "moins, zéro, trois, degré C".

**Acceptance criteria**
- [x] A weather answer with negative and decimal temperatures sounds natural to Ben.
- [x] What is shown and logged keeps the written form.

**Delivered (2026-12-07)**:
- **Why it was read badly.** The Kokoro backend splits the text at punctuation to put it back between espeak runs (`_PUNCTUATION` in `backends/kokoro.py`), including the comma between "0" and "3": a pause. espeak dropped the minus sign before a number and read "°C" as "degré C" and "km/h" as "kilomètre ache".
- **The spoken form** (`shared/spoken.py`). Just before synthesis, `jarvis talk` writes the sign, the decimal separator and the units as words from the locales (`speech.*`): "moins 0 virgule 3", "2 virgule 5 degrés", "40 pour cent", "25 kilomètres heure", "3 millimètres". Units agree in number (French: singular below 2). Digits stay digits: espeak reads them well. Ranges ("2-3 mai") and lists ("1, 2 et 3") are unchanged; in English, "1,000" is left to the voice.
- **Cost.** About 7 µs per sentence.
- **Tests and the household's location.** `.env` and `JARVIS*` variables take precedence over the values a test passes. Once Ben's `.env` held the household's location under the right names, the weather tests got it instead of their own. `tests/conftest.py` now turns both off for every test; the configuration tests turn `.env` back on in their empty folder.
- **Not yet.** Dates and large numbers are left to espeak until a session shows they need it.
- **Times (2026-12-09).**
  - In Ben's session, "Il est 19:39." was read "dix-neuf… trente-neuf". Kokoro also reads "12:00" as "douze zéro zéro" and "19h39" as "dix-neuf ache trente-neuf".
  - French times are now spoken "19 heures 39", "12 heures", "7 heures 5", from `speech.unit.hour`. Hours alone are spoken too: "9h", "24h/24", "48 h".
  - Never converted: a typographic colon ("Étape 2 : 15 minutes"), or a signed number ("-3:00").
  - Any other "h:mm" is read as a time ("Jean 3:16" too), the likeliest reading in an assistant's answers.
  - English times are left to the voice.
  - Limits of the phonemizer: "1 heure" is read "un heure", and liaisons are missing ("sept‿heures").

## P-05 — Prototype tools

**Scope**: three MCP-style tools behind a minimal in-process tool registry using the manifest format: `time_and_timers` (local), `weather` (Open-Meteo), `web_search` (SearXNG if running, otherwise disabled with a spoken notice).

**Acceptance criteria**
- [x] "Mets un minuteur de 10 minutes pour les pâtes" starts a named timer that rings and repeats until "stop".
- [x] "Quel temps fera-t-il demain ?" answers from Open-Meteo for the household's coordinates.
- [x] Tool results use the normalised envelope; Jarvis only claims success on `done`.

**Progress (2026-12-06)**: delivered in two pull requests. The first one covers criteria 1 and 3, the second one covers weather and web search.

The first pull request brings:
- the tool registry with manifests, and `policy` on every call, checked again at execution;
- the tool loop of a turn;
- the `time_and_timers` plugin;
- "stop" without the model, and the timer chime.

With the real model, Mistral Small 3.2 at temperature 0.4 often announced an action in words without calling the tool: 5 calls out of 12 requests. With temperature 0.15 (Mistral's recommendation) and a prompt that says to call the tool without announcing it, it made 10 calls out of 12. The 2 misses were Ollama dropping calls of a tool without a required parameter, now refused by the manifest loader. `tests/services/orchestrator/test_tools_model.py` passes 6 of 6. Actions are confirmed from the locales, only when the tool returns `done`.

The second pull request brings weather and web search.

- **Weather** comes from Open-Meteo. Only the coordinates leave the house, rounded to 2 decimals and read from `.env`. The free API is for non-commercial use, an exception approved in `docs/license-allowlist.md`.
- **Web search** goes through the local SearXNG. Without it, Jarvis says that search is not available.
- **Model tests**: 8 of 8 pass with the real model.

Latency, measured in the Performance profile (GPU about 100 W), from the end of transcription to the first words:

| Request | Median | Max |
| --- | --- | --- |
| Timer confirmation (one model round) | 1.13 s | 1.14 s |
| The time (two rounds) | 0.86 s | 0.93 s |
| "Je regarde." before weather or web search | about 1.2–1.3 s | |

A third pull request fixes what Ben's first session with tools showed:

- **"Est-ce que tu peux mettre un minuteur de 10 secondes ?"** got "Je ne sais pas encore le faire." 4 times out of 6. The prompt rule about what Jarvis cannot do was too broad. Reworded, the model called the tool 18 times out of 18 on three questions, and still says plainly what it cannot do (its voice, the lights, reminders).
- **After two failed weather questions, the model said "Je lance le minuteur." without starting it**, 4 times out of 5. The history held answers given without tools, and the model imitated them. A past turn now keeps its tool calls and a short form of their results (status and summary, without the data): 5 out of 5.
- **A timer without a name** is no longer called "minuteur minuteur".
- **Kokoro** reads its files from the cache before asking the Hugging Face Hub, and starts espeak-ng once at load. Loading takes 1.0 s instead of 1.9 s.
- **Two parameter schemas were broken** by a comma inside `{...}` in YAML; the manifest loader now refuses them.
- **Model tests**: 15 of 15 pass with the real model.

## P-06 — Simple memory

**Scope**: "souviens-toi que…" stores a fact in SQLite; facts are retrieved by keyword overlap (vector search comes in M5); "qu'est-ce que tu sais sur moi ?" lists them; "oublie que…" deletes.

**Acceptance criteria**
- [x] A stored fact is used in a later answer after restart.
- [x] Deletion is effective immediately.

**Delivered (2026-12-07)**, to be ticked after Ben's session:
- **Tools.** A `memory` plugin has two tools: `memory.remember` and `memory.forget`. The facts live in `data/memory.sqlite3`.
- **Recall.** The 10 facts that share the most words with the question go with it, in a `<data source="memory">` block. With 10 facts or fewer, all of them go. The block is not kept in the history, so the start of the prompt stays cached.
- **No listing tool.** "Qu'est-ce que tu sais sur moi ?" is answered from that block. The prototype's 8 tools are exactly the tool budget (technical spec, section 10), so a third memory tool would have pushed another one out.
- **Confirmations.** Both tools confirm from the locales, saying the fact back: "C'est noté : ton frère s'appelle Antoine.", "J'ai oublié que…".
- **Forgetting.** It needs no confirmation: this exception is now written in section 7 of the technical spec. When several facts match equally, Jarvis reads them and asks which one to forget.
- **Sensitive data.** Facts with six digits or more are refused. Health needs the model to detect, so it waits for M5.

**What the real model needed** (Mistral Small 3.2):

- **The model never decides to remember or to forget.**
  - In Ben's first session, "Souviens-toi que j'ai un chat qui s'appelle…" got "Noté, ton chat s'appelle…" twice without the tool call, so nothing was stored.
  - In tests, the model also wrote "J'ai oublié que…" itself, and the fact stayed.
  - So the orchestrator recognises these requests and makes the call itself, through `policy` and the registry, like "stop".
  - A request to remember holds a phrase of `memory.remember_words` ("souviens-toi", "retiens", "note que"…), or is a plain yes (`intent.yes`) to an offer from Jarvis. The model is only asked to word the fact in the second person (`services/memory/extract.py`). Its answer is checked, and anything but one plain sentence is dropped.
  - "Oublie que…" about a known fact needs no model at all (`services/fast_intents/forget.py`).
- **Tools.** `memory.remember` is offered to the model only when the request asks to remember (`offered_when`). Before that, the model stored plain news ("Mon frère arrive demain soir.") 5 times out of 5. A call to a tool that was not offered never runs.
- **The memory block.** It is sent even when it is empty. In Ben's session, an empty memory made the model look for a tool to read it, then write a `<data source="memory">` block of its own, which Jarvis read aloud. The prompt no longer calls the memory "a tool". It says the block is all Jarvis knows, and that the confirmation is automatic.
- **Empty rounds.** When the model answers nothing at all (Ollama drops a call to a tool it was not given), the round is asked again without tools.
- **Replay.** Ben's session now replays correctly 3 times out of 3. "Souviens-toi" stores the fact, the fact is known after a restart, plain news gets neither a claim nor an offer, and no markup is read aloud.

**Ben's session after P-08** (branch `ticket/P-06c-memory-claims`):

- **What failed.**
  - "Peux-tu te rappeler que mon chat s'appelle…" holds no phrase of `memory.remember_words`. The model answered "Je m'en souviendrai." and nothing was stored.
  - The model then imitated that answer: "Je vais vérifier la météo pour demain." twice, without calling the tool.
  - After a restart it said "Je ne peux pas retenir d'informations entre les sessions." Replayed with the cat renamed, this happened 3 times out of 3.
- **More ways to ask.** `memory.remember_words` now holds "te rappeler", "vous souvenir", "garder en mémoire", "enregistrer"… The model's wording of the fact still returns AUCUN when there is none.
- **No false claims.** With memory, the model's text is spoken sentence by sentence. A sentence that claims to remember (`memory.claim_words`: "je m'en souviendrai", "c'est noté", "je note"…) while nothing was stored in the turn is not said. Jarvis says `memory.not_saved` instead ("Je ne l'ai pas enregistré : pour que je m'en souvienne, demandez-moi de le retenir.") and the claim is not kept in the history, so it cannot be imitated.
  - Jarvis never stores the fact on such a claim: the model words plain news as a fact too ("J'ai passé une bonne journée." becomes "vous avez passé une bonne journée").
  - Only the model's text is checked, never the confirmations of the tools.
  - The honest message names no command to say: a quoted "« retenez que… »" was echoed by the model in later answers.
- **The prompt.** It now says the memory is kept from one conversation to the next, even after a restart, and that Jarvis always uses "vous", even when someone says "tu".
- **Replay.** Ben's session replays correctly 3 times out of 3: the fact is stored, the weather tool is called, and after a restart the cat's name is known with no denial. An unknown way to ask gets no false promise.
- **Known limit.** After two answers without tools, the model once announced the weather without calling the tool (1 time out of 3). This is the imitation already seen in P-05; it is an expected failure (`xfail`) in the real-model tests.
- **Latency.** Time to the first complete sentence, median of 5 (GPU in P4, about 95 W): "Quelle heure est-il ?" 1359 → 1448 ms, "Comment ça va ?" 597 → 660 ms, a joke 705 → 709 ms. In the real-model suite, time to the first words is 1207 ms for a timer (unchanged) and 1285 ms for the time, against 942 ms in P-08; the same probe on `main` gives 1359 ms for the time today, so that gap is not from this change.

**Ben's session after P-09** (branch `ticket/P-06d-forget-claims`):

- **What failed.** "Est-ce que tu peux oublier mon chat ?" did not reach the fact: its other words ("est-ce", "peux", "oublier") lowered the word similarity below the threshold. The question went to the model, which answered "Oui, j'ai oublié le nom de votre chat." and deleted nothing.
- **More ways to forget.** The words of the request itself ("oublier", "pouvez", "savez", "d'accord"…) are now ignored when looking for the fact (`memory.stop_words`). `memory.forget_words` adds "effacer", "supprimer", "laisser tomber", "ne garde plus", "ne retiens plus"…
- **No false claims to have forgotten.** The P-06c guard now covers forgetting too: a model sentence of `memory.forget_claim_words` ("j'ai oublié", "c'est effacé", "je vais oublier"…) while nothing was deleted in the turn is replaced by `memory.not_forgotten`, which asks to say the fact more precisely. "C'est fait." (`memory.done_words`) is a claim too when the model has just spoken of remembering or forgetting: the real model answered "Je peux oublier le nom de votre chat. C'est fait."
- **"Ok, stop !"** stops at once (`intent.stop`), without the model.
- **Replay.** The session's request deletes the fact 3 times out of 3; "laisser tomber" and "ne garde plus rien" delete it without the model; an unrecognised phrasing ("Passe l'éponge…") gets the honest message instead of a claim.
- **Limit.** "Le nom du chat" does not match "le chat s'appelle…": "nom" and "appelle" are different words. Semantic search comes in M5.

**Ben's voice session (2026-12-09, during M1-07)** (branch `ticket/P-06-refused-remember`):

- **What failed.**
  - A birth date stated without asking to remember it ("Mon fils est né le…") made the model call `memory_remember`. It copied the call from earlier turns: the tool was not offered (`offered_when`).
  - The call was refused (`failed`, "tool not offered"), but the refusal went back to the model, which answered "C'est entendu, …". Nothing was stored.
  - "Tu le retiendras ?" was not a request to remember. The model answered "Les informations… ont été enregistrées." with no call, and the passive form was not in `memory.claim_words`.
- **A copied call to remember is set aside.** A call to `memory_remember` that was not offered never reaches the model nor the conversation history (where it would be copied again); the turn log keeps it, as `failed`.
  - Alone in the first round, it gets `memory.not_saved`, also after text such as "C'est entendu.". That message holds "retenir", a phrase of `memory.offer_words`, so a plain "Oui." next asks to remember (the detection is tested; the fact is then worded from the previous question, as after an offer).
  - Beside another tool, it is left out silently and the model answers with the other tool's data.
  - In place of the answer to that data, the model is asked once more, without tools; after the answer, it is left out. A call made in a round without tools is dropped, as Ollama does, and is not logged.
  - Only `memory_remember` is handled this way: a copied `memory_forget` or `timer_start` still goes back to the model, whose claims the guard checks.
- **More claims.** `memory.claim_words` adds forms with an object ("je les ai enregistrées", "je l'ai notée") and "c'est mémorisé". The passive forms ("ont été enregistrées", "a bien été notée"…, `memory.remember_done_words`) count only once remembering is named in the question or the answer, as for forgetting: "L'album a été enregistré à Londres." after a web search is a fact, not a claim.
- **More ways to ask.** `memory.remember_words` adds "tu le retiendras", "vous vous en souviendrez", "tu t'en rappelleras"…
  - The spoken negations with "pas", "plus" or "jamais" ("tu le retiendras pas", "vous le retenez pas", "tu t'en souviendras jamais", `memory.not_remember_words`) are not requests; a tag question ("Tu le retiendras, pas vrai ?") still is.
  - `mentions` now takes several messages that outrank a phrase (forgetting and negations).
  - The formal negation ("Tu ne retiens pas les dates ?") still counts as a request, as before: it costs one call to word a fact, which should find none, as for "Tu retiens bien les dates ?".
- **Limit.** "Retenir" also means "hold back" ("Si le chien veut sortir, tu le retiendras ?"): the model then words no fact (3 times out of 3 with `gemma4:26b`), at the cost of one extra call.
- **Real model.** With `gemma4:26b`, the wording of the fact after "Tu le retiendras ?", "Retiens-le." or "Vous vous en souviendrez ?" takes the fact from the previous question, 3 times out of 3 for each; "Tu retiens bien les dates ?" still finds no fact.

## P-07 — Personality core v0

**Scope**: load `personality/core.md` into the system prompt with `assistant_name`; short spoken answers by default.

**Acceptance criteria**
- [x] Changing `assistant_name` in config changes how Jarvis refers to itself.

**Delivered (2026-12-07)**, to be ticked after Ben's session:
- **The core.** `personality/core.md` describes the character Ben asked for: modelled on the AI butler of the Iron Man films, it is composed, formal and quietly witty. It addresses everyone as "vous", children included, and says neither "Monsieur" nor "Madame" until it knows who is speaking. The slider bounds wait for M5.
- **The prompt.** The system prompt is built once at startup (`services/memory/personality.py`). It holds the Identity, Values and limits, and Tone sections, then the style note of the conversation's language, then the working rules of the language (`prompt.rules` in the locales, formerly `prompt.system`). `personality.core_path` sets the file. If the file is missing, `jarvis talk` stops with its path.
- **"Vous" everywhere.** The locale messages and the wording of remembered facts now use "vous" ("votre frère s'appelle Antoine"). Facts stored before this change keep their "tu".

**What the real model needed** (Mistral Small 3.2):
- **No example sentences in the core.** With examples, the model gave them word for word to unrelated questions ("Un choix audacieux pour qui compte dormir" about pineapple on pizza). English examples even came back in English. The core now only describes the register.
- **"Vous" even when spoken to as "tu".** "Tu peux m'aider…" once got "As-tu un genre de film en tête ?" until the style note said so.
- **"How are you".** Asked how it was, the model gave a speech about not having feelings, until the core said to answer in character.
- **A false promise.** Once, "Non merci." after an offer to note got "Je vous le rappellerai demain.", though Jarvis has no reminders. It did not happen again in 12 runs, and the test now checks for it.
- **Results.** The 35 real-model tests pass, including the tools and memory tests of P-05 and P-06. Answers stay in French despite an English core. Time to the first words is unchanged (timer 1.24 s, time 0.93 s): the system prompt is cached.

## P-08 — Turn log and trial log

**Scope**: every turn appended to `data/turns.jsonl` with text in/out, language, tool calls and per-stage latencies; "Jarvis, note que ça n'a pas marché" copies the previous turn into `trial-log.md` with a timestamp.

**Acceptance criteria**
- [x] Each turn shows end-of-speech, STT, LLM first sentence, TTS first audio timings.
- [ ] The trial-log command works by voice.

**Delivered (2026-12-07)**, to be ticked after Ben's session:
- **Turn log.** `jarvis talk` appends every turn to `data/turns.jsonl`, one JSON line each (`services/orchestrator/turn_log.py`). A line holds:
  - the end of speech, as a UTC time;
  - the milliseconds from it to the transcript, the first token, the first sentence and the first audio;
  - the question and the answer, and the language;
  - each tool call with its arguments and status, and since M1-10 what the tool answered (`summary`, `data`). Today that is weather, time and timer values and web snippets. Before account plugins (mail, calendar, M2) write here, decide how their data is scoped per person and erased with a profile. Web snippets are untrusted: anything that replays this file to a model must put them in a tagged data block;
  - whether the answer was interrupted;
  - the model and the voice;
  - the kind of turn: `answer`, `stop` or `trial`.
- **Retention.** The file holds conversation data, not a technical log. It stays in `data/` and is never committed. Turns older than `turn_log.retention_days` (30, technical spec, section 12) are removed at startup. Appending a turn takes 0.3 ms, after the answer has been spoken. Pruning 3,000 turns takes 24 ms.
- **Trial log.** "Jarvis, note que ça n'a pas marché" ("ça n'a pas fonctionné", "ce n'est pas ce que j'attendais"…) is recognised without the model, like "stop" (`services/fast_intents/trial.py`). The whole utterance must be one of the phrases of `trial.words`, so "Note que la recette n'a pas marché avec du beurre" is still a fact to remember. The previous answered exchange gets a row in `data/trial-log.md` with its turn id, once only, and Jarvis confirms from the locales. The `trial-log.md` file of the repository explains the columns and holds no entries.

## P-09 — Entry point and smoke test

**Scope**: `uv run jarvis` starts the loop; `uv run jarvis check` verifies Ollama, the model, CUDA, audio devices and SearXNG, and prints what is missing.

**Acceptance criteria**
- [ ] On a fresh laptop following `docs/getting-started-windows.md`, `uv run jarvis check` reports every prerequisite as OK.
- [x] An end-to-end test with fake engines runs in CI.

**Delivered (2026-12-07)**:
- **`uv run jarvis`** starts the voice loop (`run` is the default command; `talk` stays as another name). `satellite/app.py` assembles Jarvis from the configuration: `prepared` opens the personality core, the memory and the logs before the slow engines load; `run_jarvis` wires the engines, the audio and the tools. The command line passes the real engines and sound card, the end-to-end test the fakes.
- **`uv run jarvis check`** (`check.py`) tests every prerequisite for real, as Ben asked, and prints one line each with what to do:
  - the personality core, the memory file and the household location (a warning when missing);
  - Ollama and the model: it is listed, then answers one word (first-token time); the share of the model in GPU memory comes from Ollama's `/api/ps` (`backends/ollama.py`);
  - speech-to-text is loaded and warmed up: it fails when an NVIDIA machine falls back to the CPU;
  - eSpeak NG, then speech synthesis of a sample sentence, transcribed back in memory: at least 60% of its words must be heard;
  - the configured microphone and speaker;
  - SearXNG answers a search (a warning when missing: web search is optional in the prototype).
  - The exit code is 1 when a check failed.
- **On Ben's laptop**: every check OK in about 15 seconds; first token 2.2 s (model loading), speech-to-text on CUDA ready in 3.8 s, the sample sentence heard back word for word.
- **End to end** (`tests/test_end_to_end.py`, run by CI with the unit tests): the real configuration, personality core, memory file, logs, tools behind `policy` and voice loop, with fake engines, sound card and key. A question calls the clock; "Retenez que…" stores a fact; after a restart the fact reaches the model and is said; the three turns are in the turn log with their tools.
