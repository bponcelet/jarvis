# 0010. Commit transcribed text on agreement, not only at pauses

- Status: Accepted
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
