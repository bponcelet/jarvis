# 0009. Incremental transcription while the person speaks

- Status: Accepted
- Date: 2026-12-04

## Context

The voice budget (technical spec, section 5) gives transcription 300 ms for a 5 s utterance. P-02 transcribes the whole utterance after it ends. On the RTX 5090 laptop with `large-v3-turbo`:

- **Back to back, calls are fast**: 220–232 ms for 5 s of French. The first benchmarks were run this way and looked like a pass.
- **In real use they are not**: with Ben's voice through `jarvis listen`, the median was 346 ms, then 392 ms. Short commands (4–5 words) take about 150 ms; natural sentences of 11–30 words take 380–460 ms, whatever their duration.
- **Two causes add up**:
  - Whisper writes the text one token at a time, so the time grows with the number of words, not with the audio length. Five seconds of natural French is about 15 words.
  - After a few seconds without work, the GPU drops to its idle state (P8, 180 MHz). The next call then lands at 236–494 ms instead of about 230 ms. Keeping the GPU or the CPU busy with dummy work, and the NVIDIA "maximum performance" setting, did not fix this reliably.
- **Transcribing during speech works**: in a simulation on an 8.4 s sentence, the earlier audio was transcribed while the person was still speaking. Only the last 3 s were left when the key was released, with the earlier text as context. That final pass took **165–175 ms**, every time, with the same text as a single pass. A full pass after a pause took 282–603 ms.

Every streaming voice assistant has the same problem: it should not wait for the end of the speech to start understanding it.

## Decision

Transcription runs **incrementally while the person speaks**. The end of the utterance only triggers a short final pass over the audio that has not been committed yet.

**Contract.** `Transcriber` keeps `transcribe(audio, languages)` for complete audio, such as Telegram voice notes and tests. It gains `open_session(languages) -> TranscriptionSession`:

| Method | Behaviour |
| --- | --- |
| `feed(audio)` | Appends a block of 16 kHz mono audio. Cheap and non-blocking: the engine schedules the work in the background. |
| `partial()` | The text recognised so far (committed text plus the tentative tail), for display only. |
| `await finish()` | The final `Transcript`, under the same rules as `transcribe`: `lang` among `languages`, and `""` with confidence 0 on silence. |
| `await cancel()` | Abandons the utterance (too short, barge-in, disconnection): stops background work and drops the audio. |

**Generic fallback.** A buffered session that only calls `transcribe` at `finish` is a valid implementation, with today's latency. The fake engine and the future whisper.cpp backend use it until they have a real incremental path. Business code never needs to know which one it got.

**Commit policy for faster-whisper.**

- **Background passes:** a pass starts over the uncommitted audio once about 1 s of new audio has arrived. There is at most one pass in flight per session.
- **Commits at pauses:** text is committed only at a pause of at least 300 ms inside the utterance, found by the voice-activity filter. A cut therefore always falls in silence, never inside a word. The committed audio is then dropped, and the committed text is passed to later passes as context (`initial_prompt`).
- **Continuous speech:** if the person never pauses, nothing is committed, and `finish` transcribes the whole buffer. That is no worse than P-02.
- **Language:** with several enabled languages, it is detected once, on the first pass with enough speech, and then fixed for the session.
- **End of speech:** in the full pipeline, background passes go on during the 500 ms end-of-speech silence, so `finish` often has little or nothing left to do.

**Where it runs.** On the server, in the voice hub, fed by the satellite's audio stream: the satellite stays I/O only. In the prototype, the push-to-talk loop feeds the session in the same process.

## Consequences

- **The GPU works while people speak:** about one pass per second, each about 150–250 ms, so roughly 20% of the GPU per person speaking. With several satellites speaking at once, final passes must take priority over background passes. This is to be measured in M1 (latency suite).
- **Measuring latency:** it is measured from the end of speech to the final transcript, **after at least 3 s of idle**, and never with back-to-back calls.
- **Partial text:** it can be shown (console, `jarvis listen`) but is never sent to the LLM or logged. Only `finish` produces the transcript a turn uses.
- **Privacy:** the rules are unchanged. Audio stays in memory: committed audio is dropped as soon as it is transcribed, and the rest at `finish` or `cancel`.
- **Speaker identification** still runs on the whole utterance: the voice hub keeps the utterance audio for the speaker encoder until `finish`, then drops it.
- **Documents:** the technical specification (section 5, step 4) now describes incremental transcription. ADR 0002 is not superseded: the four interfaces stay, and `Transcriber` gains a method.
