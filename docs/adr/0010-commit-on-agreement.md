# 0010. Commit transcribed text on agreement, not only at pauses

- Status: Rejected (2026-12-05, after measurement; see [Rejection](#rejection-2026-12-05))
- Date: 2026-12-04
- Extends: [ADR 0009](0009-incremental-transcription.md), commit policy

## Context

ADR 0009 transcribes while the person speaks and commits text only at pauses of at least `commit_pause_s`, found by Silero VAD. The cut then always falls in silence. Ben's voice through `jarvis listen` (ticket P-02b) gave two very different results:

- **With pauses, it works.** When text was committed during speech, the final pass took 2–65 ms after the key release (6.7 s, 13.1 s, 5.3 s and 15.6 s utterances).
- **Fluent speech gets no commit.** Most utterances of 3.5–9.5 s had no commit at all, because Silero rarely sees a pause of 0.2–0.3 s between words or at commas. The final pass is then the whole utterance: 161–317 ms. Lowering `commit_pause_s` from 0.3 to 0.2 did not help.

So pauses alone are not enough: fluent speech, which is common, falls back to whole-utterance latency.

Streaming Whisper systems solve this with **local agreement**: words on which two consecutive passes agree are stable and can be committed, wherever they are. Whisper can return the start and end time of each word (`word_timestamps`), which tells where to cut the audio.

## Decision

A background pass can commit text in two ways. A **pause commit**, as in ADR 0009, is tried first. An **agreement commit** is new and applies when there is no usable pause.

**Agreement commit**

1. **Word timings:** every background pass asks for word timestamps, so it returns its words with their times in the uncommitted audio.
2. **Agreed words:** the agreed words are the longest common prefix between this pass and the previous one. Words are compared on their normalised form: lowercase, without punctuation.
3. **Holdback:** no word that ends within the last `commit_holdback_s` (default 1.0 s) of the audio is committed, because Whisper keeps revising the end of what it hears.
4. **Where to cut:** among the last agreed words, the cut goes after the one followed by the widest gap to the next word, at the middle of that gap. The audio before the cut is dropped. The text of the words before it is committed and becomes the context (`initial_prompt`) of later passes, as with pause commits.
5. **No agreement:** if nothing is agreed, nothing is committed. `finish` then behaves as in ADR 0009.

**Pause commits keep priority.** When the uncommitted audio contains a pause of at least `commit_pause_s`, the cut is made in that silence, as in ADR 0009.

**Configuration** (`stt`)

| Setting | Default | Meaning |
| --- | --- | --- |
| `commit_on_agreement` | `true` | `false` returns to pause-only commits, to compare. |
| `commit_holdback_s` | `1.0` | The end of the audio that is never committed. |

**Diagnostics.** Each utterance's log gives the number of pause commits and agreement commits, and the length of the pauses seen by the voice filter. It contains numbers only, never text.

## Consequences

- **The final pass no longer depends on how the person speaks.** In fluent speech it covers roughly the last 1–2 s instead of the whole utterance.
- **A cut can now fall between two words without silence.** Word timings are approximate, so a syllable could be lost or repeated at the cut. Three things guard against it:
  - the agreement of two passes;
  - the holdback;
  - cutting at the widest gap.

  The P-02b model test now also covers fluent speech without pauses: the incremental text must stay within 5% word differences of a single pass, with no repeated word at a cut.
- **Background passes cost more:** word timestamps add an alignment step to each one, roughly 10–20% more time. This is to be measured.
- **ADR 0009 is unchanged otherwise:**
  - the session contract;
  - the buffered fallback;
  - privacy (audio dropped once committed);
  - latency measured after idle.

  Engines without word timings keep pause-only commits or the buffered session.

## Rejection (2026-12-05)

Not implemented. The prototype keeps ADR 0009 unchanged: commits at pauses only. Measured with large-v3-turbo, int8_float16, on the RTX 5090, 3 s of idle before each pass, on synthesized French sentences spoken without pauses.

**Cutting the audio between words breaks the text.**

- Whisper's word timestamps touch: one word ends exactly where the next starts, so there is no gap to cut in.
- Whisper splits words: "d'acheter" came back as " d" + "'acheter". The agreement committed "Rappelle-moi d" and cut inside the word.
- On audio that starts mid-word, Whisper copied its prompt instead of transcribing. One final transcript was "Rappelle-moi d Rappelle-moi Rappelle-moi"; the incremental text was 12.9% away from a single pass (target: 5%).
- Word timestamps made each background pass 60% slower, not 10–20%.

**Committing text without cutting the audio does not pay either.** The variant forced the agreed text as the decoder `prefix` on uncut audio. The text stayed right, but a 5.2 s pass went from 253 to 228 ms on one sentence and from 240 to 239–366 ms on another. Forcing the whole sentence made Whisper invent an ending ("… prêtes. Merci.").

**The final pass has a floor that commits cannot remove.**

| Audio | Silero | Features | Encoder | Whole pass |
| --- | --- | --- | --- | --- |
| 1 s | 2 ms | 1 ms | 95 ms | 150 ms |
| 3 s | 4 ms | 2 ms | 93 ms | 207 ms |
| 5 s | 6 ms | 4 ms | 92 ms | 225 ms |

The encoder always sees 30 s of padded audio, so it costs about 93 ms whatever is left to transcribe. With fixed overhead, any final pass over speech takes about 150 ms. Committing text early only saves the generated tokens: at best about 75 ms on a 5 s sentence. The 150 ms target of ticket P-02c was out of reach, and the gain did not justify a second commit mechanism that can damage the text.

**Where the latency can really go.** When the person stops speaking before the end of the utterance, the work can start in that silence:

- Pause commits already do this with push-to-talk: 2–65 ms with Ben's voice when a pause was committed before the key release.
- Wake-word use ends the utterance on 300–500 ms of silence, enough to run the final pass inside it.

These are recorded as follow-ups, not as this ADR. Speaking in one breath and releasing the key at once stays at about 150–230 ms.

**Measuring.** The laptop's Armoury Crate profile matters: in "Silent" the GPU stays at 180 MHz (P8) and the same pass takes 220 ms or 800 ms depending on the moment. Measure latency in the "Performance" profile.
