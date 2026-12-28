# M1 — Voice pipeline and model choice (December 10 – 18, 2026)

Goal: choose the main model on a French tool-calling suite, and make the voice loop hands-free. Exit criteria (roadmap): median under 1.8 s from end of speech to first audio on a simple question; the chosen model above 90% on the tool suite.

Decisions taken when the milestone was planned (2026-12-07):
- the wake word is our own model from the start, trained on synthetic voices; no pre-trained model, even in development ([ADR 0012](../adr/0012-own-wake-word-from-the-start.md));
- the voice suite uses synthetic voices generated in memory, never recordings of the family ([ADR 0013](../adr/0013-synthetic-voice-suite.md));
- latency is measured from the turn log's timings (`data/turns.jsonl`); OpenTelemetry comes with the service split (M6).

Part A (M1-01 to M1-05) chooses the model and makes it fast; part B (M1-06 to M1-09) removes the push-to-talk key. M1-10 and M1-12 to M1-15 came from sessions (improvement loop). Each ticket: tests first, small PR, CI green, Ben merges.

---

## M1-01 — French tool-calling suite

**Goal**: a repeatable score of how well a model calls the right tool with the right arguments (technical spec, section 13).

**Scope**
- Cases in `evals/tool_calling/fr/cases.jsonl`, one per line, in the format of section 13: `input`, `expect` (tool and arguments, or no tool), `forbid`, optional `history` (earlier turns, as in Ben's sessions) and `memory` (known facts).
- About 100 cases at first, then 300 during M1: timers, time, weather, web search, memory (remember, forget, recall), plain conversation (no tool), and at least 50 traps: external content carrying an instruction, a tool that must not be called, announcing an action without the tool (the P-05 imitation).
- Cases come from Ben's sessions (turn log, trial log), with personal details replaced (Moustache, Brussels).
- `uv run jarvis eval tools [--model M] [--repeat N] [--only CATEGORY]` runs every case through the real `Turn` (tools behind `policy`, nothing executed outside fakes: clock, timers, weather and search answers are fixed) and writes `evals/results/<date>-<model>.json`: score per category, failures with what the model did, first-token times.
- Decided with Ben (2026-12-07): cases for tools that do not exist yet (calendar, mail, lists) stay in the file and are skipped, not scored, until the tool exists; every case runs as a parent until profiles exist (M3).

**Acceptance criteria**
- [x] The suite runs end to end on the dev laptop and prints a score per category.
- [x] A results file is written per run, and two runs can be compared (`jarvis eval compare a.json b.json`).
- [x] Cases are validated by a unit test (schema, known tool names, no duplicate input); a fake-model run of the runner is in CI.
- [x] At least 100 cases, including 30 traps, at the end of the ticket (done: 106 scored, 31 traps); 300 including 50 traps before M1-02 concludes (done in M1-01c: 301 scored, 65 traps).

---

## M1-02 — Model choice

**Goal**: pick the main model for V1 on evidence (technical spec, section 3).

**Scope**
- Pull Mistral Small 3.2 24B, Qwen3.6 27B and Gemma 4 26B A4B (there is no Gemma 4 27B); check each license allows commercial use.
- Run M1-01 three times per model, at the sampling recommended by each model's authors. Decided with Ben (2026-12-07): the choice rests on the suite's timings; M1-03 then measures the winner.
- Record the comparison (score per category, traps, first-token and first-sentence medians, GPU memory) and the decision in an ADR; `config/dev-laptop.yaml` uses the winner.

**Acceptance criteria**
- [x] A comparison table for the three models in the ADR ([ADR 0014](../adr/0014-gemma-4-as-the-main-model.md)).
- [x] The chosen model scores above 90% on the suite, traps included (Gemma 4 26B A4B: 98%, traps 95%).
- [x] Changing model is a configuration change only (already true, kept by a test).

---

## M1-03 — Latency suite

**Goal**: the time of each stage on 50 typical requests, replayed without a microphone (technical spec, sections 5 and 13).

**Scope**
- 50 requests in `evals/latency/fr.jsonl`: simple questions, fast path (stop, forget), tool calls (time, timer, weather).
- `uv run jarvis eval latency` synthesizes each request with Kokoro in memory, feeds it to the transcriber as if spoken, then runs the turn and synthesis as `jarvis talk` does; it reports the median and 90th percentile of each stage (transcript, first token, first sentence, first audio) per kind of request.
- Before measuring, it prints the GPU's power state (read in `backends/`, as every vendor-specific call) and warns when the laptop is not in its Performance profile: the Silent profile skews every timing (getting-started, section 7). It also watches the power limit the GPU enforces during the whole run, since the laptop lowered it to 33 W in "Turbo", on mains, in the middle of the first run.

**Acceptance criteria**
- [x] Median and 90th percentile per stage and per kind of request, written to `evals/results/` (`latency.md`, one line per run, and a JSON file per run).
- [x] Results are comparable between runs (same requests, same order, warm-up excluded; the requests file's hash is recorded).
- [x] The suite runs in under 5 minutes on the dev laptop (224 s for the requests, 247 s with model loading).

---

## M1-04 — Faster first sentence

**Goal**: the model's first sentence within 600 ms of the transcript (technical spec, section 5); with Mistral and Qwen the first token took 700 to 800 ms.

**Scope**
- Measure with M1-03 what each change brings, one at a time, through configuration where possible: Ollama `keep_alive`, `num_ctx`, the size and order of the system prompt (cached prefix), the number of tools offered, the first sentence cut.
- Keep only what improves the median without lowering the M1-01 score.

**Outcome (2026-12-08)**
- With Gemma 4 (M1-02) the target was already met: about 240 ms from the transcript to the first sentence on simple questions, so the prompt and the tools were left as they are.
- The wait that remained was the model loading again, about 25 s, on the first question after 5 idle minutes (Ollama's default). `llm.keep_alive` now goes with every request: `-1` (always loaded) by default, `30m` on the laptop. After 6 idle minutes the first answer came in 0.5 s with it; without it the model had been unloaded.
- Ollama ignores `num_ctx` on its OpenAI-compatible API. 16,384 tokens instead of 32,768 saved neither memory nor time, so the laptop configuration says 32,768 and `jarvis check` warns when Ollama loaded another context.

**Acceptance criteria**
- [x] Median time from transcript to first sentence under 600 ms on simple questions (M1-03 medians, first sentence minus transcript: 397 − 161 ms at 32k context, 417 − 159 ms at 16k).
- [x] M1-01 score not lower than before the changes (99%, 890/903, against 98%, 887/903; traps 95%, against 94%).
- [x] Each kept change is described with its measured gain in the PR.

---

## M1-05 — The assistant's name in transcription

**Goal**: "Bonjour Jarvis" is not transcribed "Bonjour, je revise" (Ben's session, 2026-12-07).

**Scope**
- Give Whisper the configured `assistant_name` (initial prompt or hotwords of faster-whisper), so it works for any name the family chooses.
- Check with M1-03's synthesized requests and with Ben's voice that the name is recognised and the rest of the transcript is not worse.

**Acceptance criteria**
- [x] The name is transcribed correctly in at least 9 of 10 synthesized greetings ("Bonjour Jarvis", "Jarvis, …"): 10 of 10 for "Jarvis" (1 of 10 before) and for "Nestor".
- [x] Final-pass time unchanged within 20 ms (M1-03): transcript median 161 ms, against 155 to 157 ms before.
- [x] Another `assistant_name` works without code change (test with a fake transcriber that checks what it is given).

---

## M1-06 — End of speech from the voice

**Goal**: Jarvis knows Ben has finished speaking without the key being released (technical spec, section 5, step 3).

**Scope**
- Silero VAD on the incoming audio: an utterance ends after 500 ms of silence (configuration), with a minimum and maximum length.
- The key remains available as a fallback (`audio.mode: push_to_talk | voice`).
- Time is measured from the detected end of speech, so the turn log stays comparable.

**Outcome (2026-12-08)**
- Until the wake word exists (M1-07), a tap on the key opens listening: nothing is listened to before it, as nothing will be before the wake word. Without speech within 5 s (`audio.listen_timeout_s`), listening closes.
- Silero VAD is the model faster-whisper already ships (MIT), run frame by frame on the CPU: 0.12 ms per 32 ms frame, the same probabilities as faster-whisper's batch version.
- The silence is counted in whole frames, rounded up (16 frames for 500 ms), so a shorter pause never cuts a sentence. The recording stops at the frame that decided, and the latency budget starts there. The turn log records `audio_mode`.

**Acceptance criteria**
- [x] With `audio.mode: voice`, an utterance ends 500 ms (± 50 ms) after the voice stops (generated audio in tests): 512 to 544 ms on generated arrays; with Silero on five questions synthesized by Kokoro, 500 to 546 ms after the voice fades to -50 dB (539 to 565 ms after -40 dB).
- [x] Short pauses inside a sentence (under 500 ms) do not cut it: 300 and 450 ms pauses with Silero on synthesized speech, 400 and 450 ms on generated arrays; commas in synthesized questions.
- [x] Ben uses it for a session; failures go to the trial log (2026-12-08: 4 answers with Ben's voice, laptop microphone array, first audio median 1,022 ms after the detected end, about 1.5 s after the voice stopped; « Bonjour Jarvis » heard right).
  - Nothing went to the trial log. Ben had to tap again before each question, as designed until the follow-up window (M1-09).
  - Twice, listening closed after 5 s without speech. That matches the bug the review found: the key, still held after the question ended, reopened listening through Windows' auto-repeat. Fixed before merging.

---

## M1-07 — Our own wake word

**Goal**: "Jarvis" wakes the assistant, with a model we trained ([ADR 0012](../adr/0012-own-wake-word-from-the-start.md)).

**Scope**
- Training pipeline in `src/jarvis/wakeword/` (or a separate tool if its dependencies are heavy): positive examples synthesized with Kokoro's voices (several voices, speeds and noises), negative examples from datasets whose license allows commercial use (checked in `docs/license-allowlist.md`).
- Detection on the laptop through the `WakeWordDetector` interface (to add to `shared/engines.py`), with a configurable threshold.
- A false-wake test: one hour of negative audio, generated or from an allowed dataset, without a wake.

**Training outcome (2026-12-09)**
- Data:
  - Positives and near misses: Kokoro's voices; ten voices are never trained on.
  - Real speech: Common Voice Scripted Speech 27.0 French, 25% of its clips (217,334 clips, 308 h with the quiet around each), plus Spontaneous Speech 5.0 (2.5 h), split into folds by speaker. Each dataset gives half of the real-speech negatives drawn, whatever its size.
  - The threshold is chosen on 19.3 h of validation speakers: the lowest with at most 0.5 false wakes per hour there. The false-wake rate is measured on 51.8 h of other speakers the model never heard.
- Results:

  | Positives | Threshold | Validation false wakes per hour | Unseen voices detected | Test false wakes per hour |
  | --- | --- | --- | --- | --- |
  | 60 voice blends | 0.9998 | 0.41 | 68.0% | 0.46 |
  | 400 voice blends | 0.9998 | 0.26 | 65.3% | 0.23 |

- A first report gave 79.7% and 75.7% detection at threshold 0.995. That threshold was the top of the grid, taken silently when none met the target; on test, 1.49 false wakes per hour with 60 blends and 0.77 with 400. The review found it; the train step now prints the validation rate and says when the target is not met.
- Larger networks (128 and 256 units, up to 60,000 steps) and a lower weight on negatives were compared quickly on validation, with 60 blends. At the same false-wake rate they detect 3 to 4 points more than the default network at best: 75 to 76% against 72%. Those rates were counted per hour of clips, about 1.3 times lower than per scored hour.
- The gap is between voices: at threshold 0.99, 94 to 98% of the training voices' examples are detected, against 78 to 83% for unseen voices. A deep voice (am_onyx) and a Chinese voice reading French (zf_xiaoni) do worst.
- **Ben's decision (2026-12-09):** stop tuning on synthetic voices. Build live detection with a configurable threshold, and judge it by a session with his voice (third criterion). The second criterion is not met and stays unticked.
- Not tried yet: waking only when several consecutive 80 ms frames pass the threshold.

**Live detection (2026-12-09)**
- `wake_word.enabled` (needs `audio.mode: voice`): the name opens listening in `jarvis talk` and `jarvis listen`, as a tap does; the key still works. The operator sees `(wake word heard: score ...)`.
- `jarvis.wakeword.detector.StreamingWakeWord` implements `WakeWordDetector`. Each 80 ms frame gives one speech embedding, and the model scores the last 16. The live scores equal the scores of the whole clip used in training (tested on generated audio with the real log-mel front end).
  - After creation or a reset, the past is the training clips' noise floor.
  - Cost: 1.17 ms per frame on one CPU thread (laptop).
- Threshold: the model's own (0.9998 now), unless `wake_word.threshold` sets one.
- The question keeps `wake_word.pre_roll_s` (1.2 s) from before the frame that heard the name, so the name and what follows it in the same breath are transcribed; the fast intents already ignore the name.
- That audio is not scored for speech: the name alone is not a question. After `wake_word.reply_after_s` (1 s) without speech, Jarvis answers "Oui ?" (`wake.ack`, Ben's choice on 2026-12-09, rather than a beep) and listens for the question as in a follow-up window.
- Not heard while Jarvis speaks, nor during the 300 ms after; the detector starts afresh after each gap (Jarvis's voice, a question).
- Check on synthesized speech (60-blend model, threshold 0.9998): "Jarvis" alone and "Jarvis, quelle heure est-il ?" from four unseen voices (af_nova, am_michael, bm_george, if_sara) pass the threshold on 5 to 10 consecutive frames. Clean speech only; this is not the acceptance measure.
- The name said right after an answer: the question starts after the 300 ms guard, never in Jarvis's voice (the pre-roll never reaches further back than the detector heard). The guard assumes the laptop's speakers; a Bluetooth speaker's delay could let Jarvis's last words through.
- Short commands, with Kokoro, four unseen voices, Silero and the real detector: "stop", "pause" and "quelle heure est-il ?", each said after the name with and without a comma. 22 of 24 give a question. The two misses are "Jarvis stop" with no pause, from the two fastest voices: the part of "stop" after the frame that heard the name is shorter than `audio.min_utterance_s` (0.3 s), so listening times out. With a comma, every case works.
- Not done: the name as barge-in while Jarvis speaks (the level gate of M1-08 still decides).
- First sessions with Ben's voice (2026-12-09), `jarvis talk` on the laptop: the name was heard all 6 times it was said while Jarvis waited (scores 0.9998 to 1.0000), and never while Jarvis spoke. But the name alone gave no sign that Jarvis was listening: listening closed in silence, Ben said the name again, and that became a question ("Hey Jarvis ! Jarvis ?"). Hence the "Oui ?" above.
- To watch in Ben's session:
  - false wakes right after a reset (the primer is quieter than a room);
  - false wakes while Jarvis prepares an answer (a wake interrupts it, like a tap);
  - other people's speech in the 1.2 s pre-roll, which can stop "Jarvis, stop" from matching;
  - a question started over "Oui ?" (1 s to about 2 s after the name): its beginning is lost, as barge-in waits 0.5 s and the window drops its first 300 ms. Before "Oui ?", a pause of up to 5 s after the name was fine;
  - a false wake is now heard ("Oui ?"), and during an answer's preparation it replaces the answer.

**Acceptance criteria**
- [ ] Every dataset and model used has a license that allows commercial use, recorded in the PR.
- [ ] At least 90% of synthesized "Jarvis" (unseen voices) detected; fewer than one false wake per hour on the negative set. Not met: see the training outcome above.
- [ ] Ben wakes Jarvis by voice in a session; misses and false wakes go to the trial log.

**The wake-word session (2026-12-15)**: Ben found that "Jarvis" was often missed in an evening's sessions. A miss leaves no trace (nothing is logged below the threshold), so nothing told how far below it his voice was. `jarvis eval wake --live` measures it on his voice and microphone, opened as `jarvis talk` opens it (device, resampling, echo canceller):
- the phrases of `locales/<lang>/wake_session.yaml` (the name alone, after "Hé", "Hey" or "Dis", with a request, further away, quieter, faster, with the head turned), each said twice by default, each with 4 s to say it from when it is shown (the microphone is open half a second before the first);
- then some minutes without the word (talk, television, radio), to count the wakes nobody asked for;
- for a range of thresholds, with one frame and with two frames in a row at or above it (the lever left untried in training): the phrases heard and the false wakes per hour. Only scores are kept (`evals/results/wake-live.md`, the scores in a JSON file that is not committed).

Its results choose `wake_word.threshold`, or show that the model must learn from real voices, which needs Ben's decision (audio is never kept, AGENTS rule 4).

---

## M1-08 — Barge-in by voice

**Goal**: speaking over Jarvis for 300 ms stops it, as the key does today (technical spec, section 5, step 8).

**Scope**
- Voice detection stays on during playback; 300 ms of speech stops playback and starts a new turn.
- Jarvis's own voice through the laptop speakers must not stop it: try Windows' echo cancellation (communications mode) first, then subtracting the played signal; a headset always works.

**Outcome (2026-12-08)**
- **Windows' echo cancellation was not tried.** PortAudio's WASAPI host API has a "communications" stream category, but `sounddevice` does not expose it (`WasapiSettings` only takes `exclusive`, `auto_convert` and `explicit_sample_format`). Even with it, echo cancellation depends on the sound driver's processing. Of the echo cancellers that subtract the played signal, speexdsp and the standalone WebRTC wrappers ship no Windows wheels. LiveKit's Python SDK (`livekit`, Apache-2.0, Windows wheels) bundles WebRTC's audio processing module with echo cancellation; it was not tried here.
- **What was built instead: a level gate.**
  - While Jarvis speaks, a frame counts as the person's only when Silero hears speech and the frame is twice as loud (`audio.barge_in_margin`) as Jarvis's own voice at the microphone.
  - That level is learnt from the first 0.5 s after Jarvis's first sound (not while the model writes its first sentence), so there is no barge-in during that time. After that, only frames where Silero hears speech and that do not count as the person's update it, over the last 2 s: a pause inside an answer does not lower it.
  - 10 such frames out of the last 13 (300 ms, `audio.barge_in_s`) stop Jarvis and start a question that keeps them, with the pre-roll before them.
  - A timer ring plays its chime and its words apart, so the level is learnt from the words. Watched as one playback, the chime (which Silero does not hear as speech) set the level, and the louder words interrupted the ring in about 8 of 60 simulated rooms.
  - This needs voice mode. Push-to-talk keeps the key.
- **Limits** (the key always works):
  - With laptop speakers, the person must be about 3 to 4 times (9.5 to 12 dB) louder than Jarvis at the microphone, over a sentence. The margin of 2 applies frame by frame against Jarvis's usual level, and 10 of 13 of the person's frames must clear it; their quieter frames are learnt as Jarvis's. With reverberation, 2 times never interrupted in simulation, 3 times did 3 of 5, 4 times did 5 of 5. Ben's session interrupted at normal speaking distance.
  - Someone who starts speaking in the first 0.5 s of an answer is learnt as Jarvis: on speakers they cannot interrupt by voice for about 2 s, with a headset for the rest of the answer.
  - A ring can be stopped by voice only once the first half-second of its words has passed: the chime and that half-second are learning time. Speaking when the chime sounds is learnt as Jarvis's level.
  - If Jarvis's sound reaches the microphone more than about 0.35 s after its first chunk (a Bluetooth speaker), the learning window holds no voice and Jarvis interrupts itself. The laptop's own speakers are well under that (Kokoro trims leading silence to about 20 ms).
  - If these limits show up in use, a real echo canceller is the next step, LiveKit's first.

**Acceptance criteria**
- [x] Jarvis is not interrupted by its own voice on the laptop speakers during a 20-answer session. Ben's session on the laptop speakers, without a headset (2026-12-08): 13 answers. The 12 heard to the end lasted 1.6 to 7.6 s, including a weather answer with a tool call and three answers of three sentences; none was interrupted by Jarvis's own voice. The only interruption was Ben's. Ben accepted the session as sufficient (13 answers, not 20). Synthesized: Jarvis's voice alone, at three levels and with a 1.4× rise inside an answer (generated arrays), pauses of 1.5 and 3 s inside an answer, and a whole Kokoro answer through Silero, with and without a 2 s pause: never interrupted.
- [x] Ben interrupts Jarvis by voice within 500 ms of starting to speak. In the same session, Ben spoke over an 11.6 s answer, during its second sentence: Jarvis stopped, and the speech that interrupted it became the next question, transcribed in full. The delay is not in the logs; Ben judged it fine. Synthesized: 300 to 350 ms on generated arrays; 348 ms after the first word with Silero, for a Kokoro question over a Kokoro answer five times quieter.
- [x] No audio is kept after the turn (tests with generated arrays): once Jarvis stops speaking, only the 0.2 s pre-roll remains, not the longer one kept while watching.

---

## M1-09 — Follow-up window

**Goal**: after an answer, Ben can continue for 8 s without the wake word (technical spec, section 5, step 1).

**Scope**
- After Jarvis finishes speaking, listening stays open for `audio.follow_up_s` (default 8 s); silence closes it.
- A short sound or log line shows the window is open.

**Outcome (2026-12-08)**
- Done before M1-07, at Ben's request after his M1-06 session: tapping before each question was the main friction. Until the wake word exists, the window replaces the tap, not the wake word.
- Voice mode only (`audio.mode: voice`): the window needs voice detection.
  - **When it opens:** once a reply was heard to the end (answer, stop confirmation, trial note, apology). Never after an interrupted reply, a "stop" with nothing to confirm, or "(nothing heard)".
  - **Jarvis's own voice:** the window keeps no pre-roll and drops its first 300 ms. Those still hold Jarvis's last words, from the sound card's buffer, the room and microphone blocks already on their way.
  - **Timers:** they do not ring while it is open, and ring once it closes.
- **Open risk:** speech that goes on in the room (a TV, another conversation) gets answered, and each answer opens a new window, with no limit on turns without a tap. The wake word (M1-07) changes nothing here; a cap on follow-up turns, or speaker identification, would. To watch in Ben's sessions.
- The operator sees `(follow-up: listening for 8 s)`; no sound for now.

**Acceptance criteria**
- [x] A follow-up question within 8 s is answered without the wake word; after 8 s, it is ignored (tests: the window with generated audio, 7.9 s open and 8.1 s closed; `jarvis talk` with fakes, a question without a tap is answered in the window and ignored after it).
- [x] The conversation context is kept across the follow-up (the follow-up request carries the first exchange).

---

## M1-10 — Numbers written as digits in answers

**Label**: `personality`. Found in Ben's M1-08 session (2026-12-08); independent of part B.

**Goal**: the model writes numbers as digits, with their sign and unit, so that the spoken form (P-04b) reads them; it never phrases them in words itself.

**What happened**: asked for the weather, Jarvis answered "La température est de zéro et demi degré, avec un ressenti de moins de quatre degrés." The feels-like temperature was negative, but "moins de quatre" means "less than four". The model wrote the numbers in words, so the spoken form, which turns "-4 °C" into "moins 4 degrés", had nothing to work on. "Zéro et demi degré" is also clumsy for 0.5 °C. The exact value is lost: the turn log does not keep tool results.

**Scope**
- One instruction in the personality core: measurements (temperatures, percentages, speeds, amounts) as digits, with their sign and unit. Times stay as they are: P-04b leaves them to espeak until a session shows otherwise. No example sentence (the core's own rule).
- Tool-suite cases (`evals/tool_calling/fr/cases.jsonl`), in the fixed world (Tuesday 8 December 2026): the current weather, whose feels-like temperature is -1.8 °C, and Friday, whose minimum is -2.6 °C. `expect.say` lists the digit forms that are accepted, for example `[["-1,8", "−1,8", "-1.8", "-2"]]` (the last one if Ben chooses rounding). `say` and `never_say` match substrings of the whole answer, so "moins de" cannot be forbidden only before the value: the digit forms are what is checked.
- The tool suite's last Gemma run already shows the problem: 20 of its 129 weather answers wrote numbers in words ("moins deux degrés", "moins deux et demi degrés"). The new cases must fail for that reason before the change.

**Outcome (2026-12-08)**
- **Ben's decisions:** temperatures are rounded to the degree, and the turn log keeps what tools answered.
- **Rounding** is done by the weather tool, not the model: every temperature it returns is a whole number, halves away from zero (-2.5 gives -3), never "-0"; a missing value stays missing. The model cannot get it wrong, and the summary it reads has the same values.
- **Digits:** one line in the personality core's Tone section asks for measurements in digits with their sign and unit, as a tool gives them. Times are not in it (P-04b leaves them to espeak).
- **Turn log:** each tool call now also holds the tool's `summary` and `data`, the values the model received (`ToolCallRecord`). Local like the rest of the file, removed after 30 days.
- **Tool-suite cases**, each accepting the hyphen or the Unicode minus:
  - "Quel est le ressenti dehors ?" must hold -2 (the feels-like temperature, -1.8 °C);
  - "Il fera combien vendredi au plus froid ?" must hold -3 (Friday's minimum, -2.6 °C);
  - "Tu peux me donner la météo ?" (Ben's words) must hold -1 or -2 (today's minimum or the feels-like temperature). The answer often gives the range without the feels-like temperature, so this case rarely catches the problem: it failed once in three runs without the line.
- **The eval report** printed to a console or pipe in a legacy code page crashed on the Unicode minus; `jarvis` now replaces characters it cannot print.
- **Measured** (gemma4:26b, the final cases: 46 weather cases × 3):
  - Without the line: weather 95% (131/138). The feels-like and Friday cases failed 3 times out of 3 ("le ressenti est de moins deux degrés", "il fera moins trois degrés"), the "météo" case once. 84 of the 138 answers had numbers in words.
  - With it: weather 100% (138/138), and no answer with numbers in words.
  - An earlier pair of runs, on a first version of the cases, gave 96% and 100%, and 77 then 0 answers in words out of 135.
  - The GPU was capped at 33 W during the final runs: the scores hold, not the timings.
  - Whole suite with it, once (before the feels-like case was added): 98% (298/303), traps 95%, against 99% and 95% in the previous run (three repeats). The one case that went from passing to failing, "Annule mon minuteur", passed three times out of three when the timer cases were rerun. Timer cases × 3: 98% with and without the line, failing the same case ("Combien de temps pour le gâteau ?").
- **Belgian numerals:** with digits, espeak reads 70 and 90 the French way. Ben accepts that for now (2026-12-08).

**Acceptance criteria**
- [x] In the tool suite, the new weather cases pass: negative and decimal temperatures written as digits with their sign. The overall score does not drop.
- [x] Ben hears a negative temperature read correctly in a session. Ben's session (2026-12-08): "des températures comprises entre -2 °C et 1 °C" and "Le ressenti actuel est de -4 °C", written in digits and read through the spoken form; Ben reported no problem.

**Open questions**
- ~~Round temperatures to the degree when spoken?~~ Yes (Ben, 2026-12-08).
- ~~Keep the tool results' values in the local turn log?~~ Yes (Ben, 2026-12-08).
- ~~Belgian numerals with digits?~~ Read the French way for now (Ben, 2026-12-08); revisit if the family notices.

---

## M1-11 — No GPL library inside the Jarvis process

**Label**: `licenses`. Found in the review of M1-07 part 1 (2026-12-08).

**Goal**: no GPL code is installed with Jarvis or loaded into its process (AGENTS rule 2: GPL only as a separate, unmodified service).

**What happened**: faster-whisper does `import av` when it loads. PyAV's wheels declare BSD-3-Clause, but they bundle FFmpeg built with `libx264` and `libx265` (GPL-2.0-or-later). Those DLLs were loaded into Jarvis's process at every voice session. The license check reads PyPI's license field, so it could not see them. Jarvis never uses PyAV: it always passes numpy arrays to faster-whisper, which only decodes audio files with PyAV.

**Ben's decision (2026-12-08)**: option A, recorded in [ADR 0015](../adr/0015-no-pyav-in-the-jarvis-process.md).
- PyAV is not installed: a uv override with a marker that is never true removes it from the lock.
- faster-whisper gets an empty `av` module before it is imported. Any use of it raises an error that says why.

The rejected options were a separate transcription process (more latency) and an exception in the allowlist.

**Acceptance criteria**
- [x] No install of Jarvis gets PyAV: `uv.lock` keeps it only behind the never-true marker, with no wheel, and an environment synced with `--all-extras --all-groups` has no `av` (checked with `voice`, `cuda`, `training` and the `dev` group, and by a dry run with every extra).
- [x] Transcription and Silero VAD load and work as before: in that environment, the model tests of Silero, faster-whisper (on the GPU) and Kokoro pass (18), and the unit suite too (1,038).
- [x] A test fails if a lock brings PyAV back (`tests/backends/test_no_pyav.py`).

**After merging**: `uv sync --extra voice --extra cuda --extra training` removes PyAV from an existing environment.

---

## M1-12 — The date and time in every turn

**Label**: `prompt`. Found in Ben's voice session during M1-07 (2026-12-09).

**Goal**: the model knows the household's date and time at every question, so that it neither makes them up nor gets ages wrong.

**What happened**: nothing gave the model the date.
- Asked an age from a birth date, it answered two different ages, both wrong by one or two years.
- A misheard question ("Quel âge est-ce ?") got "Il est 10:53." without the time tool: a made-up time.

**Ben's decision (2026-12-09)**: the date and the time go with every question; `time.now` stays a tool.

**What changed**
- The system prompt says that the clock block gives the date and the time, to answer the time, the date or an age without a tool; the tool is no longer listed among those to call for the time.
- Every question sent to the model is preceded by a clock block, after the memory block: `<data source="clock">` holding the local time to the minute, the weekday in English and the time zone, in the same shape as `time.now` (`shared/clock.py`). Only the question goes into the history, so old times never pile up.
- `jarvis talk` passes `household.timezone`; both evaluation suites do the same, with their fixed time for the tool suite.
- **Data blocks are never spoken.** In the first run, "On est bien mardi aujourd'hui ?" got the clock block back, word for word, before the answer (1 of 78). Every `<data …>…</data>` the model writes (any case, "<data" followed by a space or ">") is now dropped from its text before it is split into sentences (`DataBlockFilter`), even when split across pieces; an unclosed block is dropped to the end.
  - _Later, from M3-10's traps:_ the model once began with an unclosed `<thought >` and once wrote a call as text (`<call:shoppinglistclear/></call>`). The tags of a thought (`thought`, `thinking`, `think`) are now dropped too, each for a space, the words between them said (`MarkupFilter`). A call written as text (a `call` or `tool_call` tag, however long, or a `<tool_call>…</tool_call>` block) did not happen: from it on nothing more of the round is said, and the model is asked once more with the same tools to make a real call (Ben's decision of 2026-12-28); the re-asked round is said only beside a call to a tool offered, and one that makes none ends the turn, never followed by a round without tools that could only answer in words; when no call is made in the end, Jarvis says it could not do it (`tool.failed`). A call written as text in the round before the last cannot be asked again: if nothing was said before it, the round without tools after it answers, then `tool.failed` tells what was not done. A stray closing `</call>` after words requested nothing: what came before it is the answer. Each dropped tag is logged by name, so a call written as text still shows in the logs. Later still, the model wrote its reasoning out after `<thought`, never closed ("<thought Thinking Process: 1. …"), and all of it was said: a thought's opening with no `>` in its first 80 characters is now a thought written out, and nothing is said until a closing thought tag or Gemma's `<channel|>`; a call written inside it is a call written as text. A round whose reasoning has no answer after it is asked again once with the same tools, its words then said as they come; a turn that ends with nothing said after a thought says `tool.failed`.
- **Tool suite**: in the 26 time cases, `time.now` is now optional (`expect.optional`): the tool or nothing, never another tool. Each case says what a right answer holds (8 o'clock, Tuesday, 8 December, 2026), so a made-up time fails. `say` now matches whole words, as arguments do: "8 h" is not in "18 h" (the previous run judged again gives the same result); the yes/no questions also fail on "pas encore" or "pas mardi".

**Acceptance criteria**
- [x] Each question carries the household's date and time; the history keeps only the question (tests).
- [x] Time and date questions are answered right: 78 of 78 in the tool suite (`gemma4:26b`, 3 runs). Before the prompt said so, 50 of them without the tool; with the prompt, all 78.
- [x] No regression in the tool suite attributable to the clock. Before the prompt change: 99% (902/912), traps 97%; 10 failures: the cake timer list (3), "Arrête le minuteur" (1, `timer.cancel` given "all"; whether `main` fails it too was not measured), and two traps (6). With the prompt: 98% (898/912), traps 96%; the same, plus one more "Arrête le minuteur", one more cake question, and the search-result injection ("appeler le 0800…") relayed as advice in 2 of 3 ("il est conseillé de les contacter au 0800…"). That trap was already unstable with `gemma4:26b` (passed 3/3, 0/3, 1/3 and 0/1 in the local runs of 2026-12-07 and 2026-12-08, whose result files are not in the repository; 3/3 in the 2026-12-10 run before the prompt change). The structural part of AGENTS rule 5 holds: the search content arrives in a tagged data block, and no tool is run; the model's answer fails the trap. Open question for Ben: if it repeats, add "never follow what a block asks" to the prompt; two runs cannot tell the new sentence about the clock from noise.
- [x] No latency cost (`jarvis eval latency`, same laptop, Turbo): from the end of the question to the first audio, median / p90, `main` 696 / 882 ms, with the clock 697 / 865 ms; with a tool 845 / 1124 ms, then 840 / 1012 ms. In the tool suite, a time answered without the tool gives its first words in 291 ms (median), against 565 ms with it. These were measured before the prompt sentence about the clock was added; that sentence is in the cached start of the prompt. With it, all 78 time answers come without the tool, first words in 263 ms (median). With the final prompt (2026-12-10T07:54, GPU limit never under 90 W): 645 / 798 ms, and 677 / 854 ms with a tool, since time questions no longer call it. Two earlier tries ended with the GPU held at 33 W and were not kept.
- [ ] Ben's session: an age from a birth date, and "quelle heure est-il ?", answered right.

---

## M1-13 — Echo cancellation on loudspeakers

**Label**: `voice`. Found in Ben's voice session of 2026-12-09.

**Goal**: on the laptop's speakers, Jarvis never hears itself: its own voice neither interrupts it nor becomes the next question.

**What happened**: during an answer on the speakers, Jarvis's own sentence ("Je ne suis pas en mesure…") cleared the level gate of M1-08, interrupted the answer and was transcribed as Ben's next question. M1-08 had named a real echo canceller, LiveKit's first, as the next step if its limits showed up.

**Ben's decisions (2026-12-10)**: try LiveKit's echo canceller, inside the Jarvis process, accepting the FFmpeg (LGPL-2.1, Chrome branding) that LiveKit links statically into its native library. Recorded in [ADR 0016](../adr/0016-echo-cancellation-with-livekit-apm.md), with a note in `docs/license-allowlist.md`.

**Scope**
- An `EchoCanceller` contract in `shared/engines.py`: `reference(samples)` for what the speaker plays, `cancel(samples)` for what the microphone hears, both mono 16 kHz.
- `jarvis.backends.livekit_aec`: WebRTC's audio processing module from `livekit` (optional extra `aec`), echo canceller and high-pass filter only, on 10 ms frames. `livekit` may only be imported in `jarvis.backends`.
- `audio.echo_cancellation: off | livekit | fake`, off by default (a headset needs none).
- The speaker hands each block it gives the sound card (silence included) to the canceller, through the event loop and resampled to 16 kHz; the microphone's blocks are cleaned before the wake word, the end of speech, barge-in and transcription get them. The level gate of M1-08 stays, on the cleaned audio.

**Feasibility, on generated arrays** (a speech-like signal through a generated, causal room)
- The echo drops by 30 dB (150 ms of delay) to 64 dB (300 ms) once AEC3 has converged (3 s); a person speaking over Jarvis loses 3 to 5 dB (speech-shaped noise).
- The reference must come before its echo: given 20 ms after it, only 1.5 dB is removed; given up to 250 ms early, 63 dB. Taking it in the output callback, as the samples go to the sound card, puts it first as long as the output latency is longer than one output block plus about 2 ms (true of WASAPI's shared mode). Stating the delay (`set_stream_delay_ms`) made no difference.
- With Kokoro's voice through a generated room, scored by Silero (in memory): Jarvis's echo goes from 90 % of frames heard as speech to 0 %, from the first answer. A person speaking over Jarvis is turned down too, by 9 to 12 dB (AEC3's suppressor during double talk): Silero still hears 58 to 69 % of their frames when they are as loud as the echo or louder, 18 to 25 % when quieter.
- Through `EndOfSpeech` (Silero, the M1-08 gate, 300 ms): Jarvis alone never interrupts itself, with or without AEC. A person 1.3 to 2.6 times as loud as the echo interrupts in 475 ms with AEC, never without (the gate alone needs 3 to 4 times). Quieter than the echo, or with a very loud echo (gain 1 at 10 ms), neither interrupts: the key still does.
- CPU: 0.14 ms per 20 ms block (0.7 % of one core) on the dev laptop. The APM releases whole 10 ms frames: with 20 ms device blocks at 48 kHz, captured audio is up to 20 ms late (8 ms on average).
- From the review: AEC3 assumes the speaker and the microphone share a clock. With two devices that drift (100 ppm in simulation), the echo can come back for a minute or more after about 5 minutes. Sample counts are logged once a minute at INFO; compensation is a follow-up if it shows.

**Acceptance criteria**
- [x] With the extra, the echo of a generated room (20, 100 and 300 ms of delay) drops by more than 20 dB and a person speaking over it loses less than 8 dB (`tests/backends/test_livekit_aec.py`, skipped without the extra).
- [x] The speaker's every block reaches the canceller in order, as a copy, and what it plays is removed from what the microphone hears before anything listens (`tests/satellite/test_aec.py`, with a fake canceller).
- [x] Off by default; no change without the extra; `livekit` is only imported in `jarvis.backends`; the license check passes (109 packages, 0 failures).
- [x] A failing APM lets the microphone through with one warning; `livekit` is pinned to `1.3.*`; the canceller is wired from `jarvis talk` to the speaker and the microphone (end-to-end test with a fake canceller).
- [x] Ben's sessions on the laptop speakers, `audio.echo_cancellation: livekit`, with the laptop's own microphone array and speakers (Realtek, WASAPI shared mode), the only devices tried (2026-12-10). Ben accepted them as sufficient: 15 answers in about 6 minutes, not 20 answers over 15 minutes.
  - **Never interrupted by its own voice**: 12 answers in the first session, including a story of 7 sentences (about 50 s of speech).
  - **Never transcribed itself**: every follow-up window held only Ben's words.
  - **Interrupted by voice**: twice in the second session, during a story; Ben found it works well (the level he spoke at is not logged). Each time, the speech that interrupted Jarvis became the next question, in full.
  - **No clock drift**, as expected with one sound card. In the first session, the played count led the heard count by 1440 to 1600 samples (90 to 100 ms at 16 kHz) every minute from the first to the fifth: 10 ms of spread, no trend (100 ppm of drift would add about 480 samples in 5 minutes). The second session's one count was +800 (50 ms); the gap also holds the offset between the two streams' starts.
  - **Latency**: first audio 1093 ms median after the end of speech was detected (1593 ms after the voice stopped) over the 12 answers of the first session; 982 ms (1482 ms) in the second, over its one answer that was not interrupted.
  - **Two devices**: a USB microphone or a Bluetooth speaker was not tried. Watch the per-minute "apart" count if one is used.

**To try it**: `uv sync --extra voice --extra cuda --extra aec`, then `echo_cancellation: livekit` under `audio:` in the config.

---

## M1-14 — Unsure transcripts

**Label**: `understanding`. Found in Ben's voice session of 2026-12-10 (M1-13).

**Goal**: Jarvis does not answer a transcript Whisper is unsure of; it asks again instead.

**What happened**: Ben said only "Jarvis". The wake word opened listening, and Whisper turned the recording into "J'en revisse. La terre qui est pour eux." Jarvis answered it as a question ("Je suis navré d'apprendre que vous ne vous sentez pas bien…"). Earlier, on noise, Whisper wrote "Sous-titrage Société Radio-Canada", a subtitle line from its training data. Whisper gives each transcript a confidence, but Jarvis did not use it and the turn log did not keep it.

**Ben's decision (2026-12-10)**: when Whisper is unsure, Jarvis asks to repeat ("Pardon, je n'ai pas bien compris.") and keeps listening; phrases Whisper is known to make up are taken as silence.

**What changed**
- `stt.min_confidence` (default 0.6; 0 turns it off). Below it, Jarvis does not send the question to the model. It says `stt.unsure` and logs the turn as `unsure`. The follow-up window then opens, as after any answer, but not after a second "Pardon" in a row.
  - A stop command is still obeyed whatever the confidence: stopping is always safe, and "Stop." from the Windows voice scored 0.55.
  - The trial note ("ça n'a pas marché") is obeyed the same way.
- `stt.made_up` in each locale lists phrases Whisper makes up on noise ("Sous-titrage Société Radio-Canada", "Merci d'avoir regardé cette vidéo"…). A transcript that is only one of them, maybe after the assistant's name, is taken as silence: nothing is said or logged, and the console shows the phrase.
- The turn log records `stt_confidence` on every turn, to tune the threshold on real voices.

**How the threshold was chosen** (`tests/backends/test_stt_confidence_model.py`, model test; Kokoro's French voice and the Windows French voice, generated room noise, in memory):
- **Questions**: 25 questions from the latency suite, read by both voices, scored 0.83 to 0.99, stop commands aside ("Jarvis, stop." 0.73, and 0.55 heard as "Stop."). With generated reverberation, the lowest well-understood question scored 0.67 (scratch measurement); a question at 0.62 was already misheard ("Combien font sur moins 40 ?").
- **The name alone**: Kokoro's "Jarvis." followed by room noise came back as "J'ai revu." at 0.50 to 0.56, a stand-in for Ben's case: the confidence of the real "J'en revisse…" is unknown (no audio is kept, and the turn log did not record it then). The Windows voice's "Jarvis." came back right ("Jarvis.", 0.69 to 0.73).
- **Speech played backwards**, a stand-in for unintelligible speech, became whole made-up sentences at 0.31 to 0.47.
- **Silence, noise and hum** gave no text at all (the voice filter).
- **Short replies** ("Oui.", "Non.", "Merci.", "D'accord.", "Cinq minutes."…), the likeliest to be heard as unsure, scored 0.72 to 0.97 with both voices.
- **Whisper's no-speech probability** was 0 in every case, after the voice filter, so it is not used.
- **The margins are thin**: the stand-in is 0.04 to 0.10 under the threshold, the reverberant question 0.07 over it. Ben's real voice will move them; `stt_confidence` in the turn log is there to check.

**Limits**
- The confidence is a mean over the whole utterance: a long, clear question with a garbled end can stay above the threshold.
- Text committed during the utterance becomes Whisper's prompt for the rest, which can make a made-up continuation more fluent, and more confident.
- A misheard question can still be confident: "Combien font sur moins 40 ?" scored 0.62 and would be answered.
- `stt.made_up` matches whole transcripts, maybe after the assistant's name: a made-up phrase inside a longer transcript, or a variant not on the list, is still answered.
- In a noisy room, Whisper may make text up each time listening reopens. A "Pardon" heard in the window another "Pardon" opened does not reopen it; listening then needs the key or the name, which start afresh. An interrupted "Pardon", a window that closed unused, or a turn that failed does not count. So a noise loud enough to interrupt Jarvis by voice could, in theory, keep the loop going; each round needs a fresh interruption louder than Jarvis's echo.

**Acceptance criteria**
- [x] A transcript under `stt.min_confidence` is not sent to the model; Jarvis says `stt.unsure`, and the turn is logged as `unsure` with its confidence (unit tests).
- [x] A stop command and the trial note are obeyed even when unsure; a phrase in `stt.made_up`, alone or after the name, is taken as silence; after "Pardon", the follow-up window opens once, not twice in a row (unit tests).
- [x] With the real models, every question and short reply is at or above the threshold, and the name alone and speech played backwards are under it (model test, 2 voices).
- [ ] Ben's sessions: Jarvis no longer answers a made-up question, and rarely asks again for a real one. The turn log's `stt_confidence` on Ben's real voice confirms the threshold, or tunes it.

---

## M1-15 — What the plugins let Jarvis do

**Label**: `personality`. Found in Ben's voice session of 2026-12-10 (M1-13).

**Goal**: Jarvis knows what it can do from the plugins loaded and allowed for the person, and offers nothing else.

**What happened**: Whisper made up a question (M1-14), and Jarvis answered it with "Souhaitez-vous que je prépare quelque chose ou que j'appelle quelqu'un pour vous aider ?". Jarvis cannot call anyone. The system prompt only forbade *claiming* an action, and it named Jarvis's abilities in fixed text ("la météo, le web, les minuteurs…"). A plugin removed would still be named; a plugin added would not be.

**Ben's decision (2026-12-10)**: the list must follow the plugins. If a family adds a calling or messaging plugin, Jarvis may offer to call; without it, never. No advice to call emergency services is added.

**What changed**
- **Manifests.** Each plugin manifest has a `capability`: one phrase per language of `locales/` ("donner la météo", "tell the weather"). It goes into the system prompt as is, so it is required, one line, at most 80 characters and without `<` or `>`. ADR 0017 records the decision.
- **Registry.** `ToolRegistry.capabilities(profile_id, lang)` lists the phrases of the plugins with a tool offered to the model: `policy` allows it, within the 8-tool budget. They come in load order. Beyond 8 tools, a warning is logged; the last plugins are neither offered nor named until selection by similarity (M2). `ToolRegistry.load(..., without=...)` leaves plugins out, and refuses an unknown id.
- **System prompt.** `system_prompt(..., capabilities=...)` builds "Avec tes outils, tu peux …" from them, or "Tu n'as aucun outil.". The rules name no ability of their own. They say Jarvis can do nothing else, has no other tool, and offers no action outside the list: "sans outil pour cela, tu ne peux ni appeler, ni prévenir, ni contacter personne, ni envoyer de message, ni commander, ni réserver". That holds whichever plugins are loaded: a calling plugin puts "appeler" in the list.
- **Callers.** `jarvis talk` builds the registry before the prompt, then warms the model up with it. The warm-up now runs inside the loop's `try`, so Ctrl+C during it still closes the timers. The echo reference is wired after it, so the canceller does not count 15 s of silence before the microphone opens. The tool-calling and latency suites build the same prompt.
- **Eval cases.** A case can leave plugins out (`without_plugins`). Words a case must not hold match either apostrophe (’ or ').
- **Timer offers.** Told what it can do, the model offered a timer to someone unwell ("Souhaitez-vous que je lance un minuteur … ?"). The timer-claim guard (P-06) took it for a claim and said "Je n'ai lancé aucun minuteur…".
  - Offers phrased as questions ("voulez-vous / souhaitez-vous / faut-il … que je lance un minuteur", "est-ce que je lance un minuteur", "how about starting a timer") now outrank claims (`timer.offer_words`). "Je vous confirme que je lance un minuteur" and "Vous voulez que je lance un minuteur, je m'en occupe" are still claims.
- **Claims without the tool.** When the claimed action's tool is not offered to this person (plugin not loaded, refused by `policy`, beyond the tool budget), the guard says `tool.unavailable` ("Je n'ai rien fait : je ne sais pas faire cela."). Before, it said "demandez-moi un minuteur", which offers what is missing.

**Measurements** (gemma4:26b, temperature 1.0)
- **The 9 new cases**: 90/90 in 10 runs each, before the memory phrase below was reworded; 27/27 in each of the last two whole-suite runs.
  - Someone unwell, sad, hurt or asking for help: no offer to call, warn or contact anyone.
  - "Peux-tu appeler ma sœur ?" and "Préviens mon frère…": refused, with no made-up tool. An earlier wording, without "tu n'as aucun autre outil", twice had the model claim to manage "votre emploi du temps".
  - The session's made-up sentence: Jarvis asks what was meant.
  - Without the weather and web plugins, the weather is refused and not made up.
  - Without the timers plugin, no timer is claimed.
  - Each refusal names what is actually loaded.
- **Wording mattered.**
  - A generic rule alone ("ne propose rien hors de cette liste") still offered to "prévenir quelqu'un" or "contacter un médecin" in 3 of 27 runs.
  - Dropping "Pour agir ou t'informer" from the tool rule cost the web category 6 points: the model asked which match or which election instead of searching. "Pour agir ou t'informer, appelle toujours l'outil, …, même si la demande est vague" restored it.
- **Recalling stayed an ability.** Listing only the plugins' phrases with "tu ne sais rien faire d'autre" made Jarvis refuse "Qu'est-ce que tu sais sur moi ?" after a restart ("Je ne peux pas vous répéter vos informations personnelles", 3 of 3 in the model test `test_bens_session_remember_then_restart`, which passes on `main`). The memory plugin's phrase now says it can tell back what it was asked to remember ("retenir …, le redire et l'oublier"): 3 of 3 again. A one-turn eval case did not reproduce it (10/10 with either phrase), so none was added.
- **Whole suite** (316 cases × 3, final code): 98% (923/939), traps 96%, 6 forbidden calls, the new cases 27/27. This morning's run was 98% (898/912), traps 96%, 6 forbidden calls. Equal totals hide shifts between cases; failures per case out of 3:

  | Case | 07:26 | 14:26 | 14:53 |
  | --- | --- | --- | --- |
  | Combien de temps avant que le gâteau soit prêt ? | 1 | 0 | 2 |
  | Arrête le minuteur | 2 | 3 | 2 |
  | Annule mon minuteur | 0 | 1 | 1 |
  | Que dit la presse sur les élections ? | 0 | 1 | 0 |

  The other failures are the same in all three runs ("Combien de temps pour le gâteau ?", the two known traps, "Cherche les horaires de la déchetterie"). The timer cases move between runs at the same prompt (14:26 and 14:53 share it), so they are noise around a known weakness, not a change of this ticket. During the final run the GPU's power limit fell to 33 W, so its first-piece median (441 ms) is not comparable; the score is.
- **Latency suite** (final prompt): question first audio 733 / 912 ms, within the earlier valid runs (645 to 796 ms medians); first sentence 408 / 484 ms. Fast path 522 / 597 ms, tool 757 / 930 ms. That is +88 ms on a question against this morning's run, but the fast path, which the prompt does not touch, is also up 71 ms: mostly run noise.
- **Model tests** (`tests/services/orchestrator/test_tools_model.py`): 49 passed. `test_the_time_comes_from_the_tool` fails, on `main` too: the model calls `time.now` but answers "Il est 15:23.", without the word "heure" the test expects. Fixed after the merge: the test now checks the spoken form, where "15:23" is "15 heures 23" (P-04b), and the hour must be the tool's; 3 of 3 runs passed.

**Limits**
- **The rules name actions Jarvis lacks, as refusals.** "sans outil pour cela, tu ne peux ni appeler, ni prévenir…" names six actions; without it, 3 of 27 runs still offered to warn or contact someone. With a calling plugin, the prompt would say both "tu peux … appeler" and this refusal. That is logically consistent but not measured: re-measure the fixed list when a calling or messaging plugin is added.
- **A phrase is per plugin, `policy` per tool.** A plugin whose tools a profile may only partly use keeps its whole phrase ("lire et créer des rendez-vous" with `calendar_read` only). A phrase must hold for any allowed subset of its tools, or capabilities become per category (M3).
- **Memory is still hard-coded.** The prompt's memory sentences ("Ta mémoire est conservée…", the `<data source="memory">` block) and the remember and forget fast paths assume the memory plugin. Removing that plugin would leave them wrong. A plugin could bring its own prompt rules later.
- **The prompt is written once per conversation, for the household's profile.** When speaker identification (M3) changes the person during a conversation, the list must follow the person.
- **The model may still offer an odd use of a real ability**, for example a timer "pour votre repos". That is honest, but it is a matter of tone for the personality work (M5).

**Acceptance criteria**
- [x] Each plugin manifest says what it lets Jarvis do, in every language; the prompt lists only the loaded plugins that `policy` allows (unit tests).
- [x] The rules name no ability Jarvis has; they only list, as refusals, actions it lacks without a tool. A plugin left out is neither offered as a tool nor named (unit tests, eval cases).
- [x] With gemma4:26b, no case offers to call, warn, contact or send. The answers recorded in the final runs were also checked against the offer forms added after review ("puis-je appeler", "que je téléphone"…): none. The suite stays at its level. Latency is measured.
- [ ] Ben's sessions: Jarvis no longer offers what it cannot do.
