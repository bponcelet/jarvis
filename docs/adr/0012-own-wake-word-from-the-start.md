# 0012. Our own wake word from the start, trained on synthetic voices

- Status: Accepted
- Date: 2026-12-07

## Context

[ADR 0005](0005-wake-word-and-tts-licensing.md) allowed openWakeWord's pre-trained models (CC BY-NC-SA 4.0) for local development, never shipped. AGENTS.md is stricter: no dependency, model or dataset under a non-commercial license. When planning M1, Ben chose to follow AGENTS.md: a non-commercial model in development would shape thresholds, tests and habits that the product could not keep.

Training needs many spoken examples of the name. Recording the family is not possible at this stage (AGENTS.md rule 4: no audio on disk), and the product must train any name a family chooses (technical spec, section 5).

## Decision

- No pre-trained wake-word model is used, even in development. This narrows ADR 0005, which otherwise stands.
- From M1, the wake word is our own model, trained on synthetic voices: positive examples of the name synthesized with Kokoro's voices (several voices, speeds and background noises), negative examples from datasets whose license allows commercial use.
- Training computes the audio features in memory and stores only those features, never audio files: synthetic voices hold no family voice, but rule 4 stays simple to check.
- Every dataset and model used for training is listed with its license in `docs/license-allowlist.md`.

## Consequences

- M1-07 builds the training pipeline before Jarvis can be woken by voice; the push-to-talk key and the voice end-of-speech (M1-06) are used until then.
- Kokoro has one French voice; most positive examples come from its other voices. Whether synthetic voices generalise to the family's voices is measured in M1-07 with Ben's voice, live, without recording.
- The same pipeline later trains the name a family chooses (M12).

## Note (2026-12-08): one pre-trained feature extractor

Ben allowed one pre-trained component under our own classifier, for M1-07:
- **Google's speech_embedding** (Kaggle `google/speech-embedding`, TensorFlow 1 module, license Apache 2.0 on its Kaggle record). It turns 16 kHz audio into 96-value embeddings, one every 80 ms. It is a generic speech feature extractor, trained by Google on its own data, not a wake-word model. Synthetic positives generalise much better on top of it (the reason openWakeWord uses it).
- **We convert it to ONNX ourselves**, from Google's module, with a one-off script whose dependencies (TensorFlow, tf2onnx) are not the project's.
- **openWakeWord's ready ONNX files are not used.** Their README puts "all of the included pre-trained models" under CC BY-NC-SA 4.0, and five issues asking whether that covers the two feature models (#313, #338, #346, #348, #357) had no answer from the author on this date.
- **Negative examples:** Common Voice French (CC0-1.0), from Mozilla Data Collective, read and decoded in memory; only the embeddings are stored.

The decision above otherwise stands: no pre-trained wake-word model, and the classifier is ours.
