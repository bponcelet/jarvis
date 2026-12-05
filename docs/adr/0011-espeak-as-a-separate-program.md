# 0011. Kokoro's phonemes from espeak-ng run as a separate program

- Status: Accepted
- Date: 2026-12-05
- Resolves: [ADR 0005, open question of 2026-12-03](0005-wake-word-and-tts-licensing.md#open-question-2026-12-03-kokoros-phonemizer-is-gpl)

## Context

Kokoro (Apache-2.0) reads phonemes, not text. For French, Kokoro was trained on the phonemes of espeak-ng, which is GPL-3.0.

The `kokoro-onnx` package loads espeak-ng **inside our process**, through two packages: `phonemizer` (GPL-3.0-or-later) and `espeakng-loader`, whose wheels bundle the espeak-ng library. That makes Jarvis a combined work with GPL code. It was allowed only as a temporary development exception (M0-07), to be resolved by ticket P-04.

Three options were considered (2026-12-05):

| Option | License | Quality | Cost |
| --- | --- | --- | --- |
| **espeak-ng as a separate, unmodified program**, called on the command line | Clean: programs that communicate through pipes and command-line arguments stay separate works (FSF GPL FAQ, "aggregate"), the same rule ADR 0005 set for Piper | Same as today: these are the phonemes Kokoro was trained on | Install espeak-ng separately; one program run per sentence |
| An Apache-2.0 neural grapheme-to-phoneme model (northlight-ai) | Model licensed Apache-2.0, but its training lexicons may be CC-BY-SA | Unknown: only the author's figures | One more model to validate |
| Speech synthesis as a separate GPL service | Our service code would become GPL | Same | A second service to maintain |

## Decision

1. **espeak-ng runs as a separate, unmodified program.** `KokoroSynthesizer` gets phonemes by running `espeak-ng -q --ipa` with the text on standard input, one run per sentence. espeak-ng is never imported, linked or bundled: the operator installs it like Ollama (`winget install eSpeak-NG.eSpeak-NG` on Windows, `apt install espeak-ng` on Linux). `tts.espeak_path` points to it when it is not on the PATH.
2. **Jarvis runs the Kokoro ONNX model itself**, with onnxruntime. It no longer uses `kokoro-onnx`, which depends on `phonemizer` and `espeakng-loader`. Running the model is a few dozen lines:
   - map the phonemes to the model's vocabulary;
   - pick the voice's style vector for that number of phonemes;
   - run the model.
3. **Model and voices** come from `onnx-community/Kokoro-82M-v1.0-ONNX` on Hugging Face (Apache-2.0). They are downloaded once to the Hugging Face cache, like Whisper. The model file is configurable (`tts.model_file`), and the French voice is `ff_siwis`.
4. **The exceptions are removed.** `kokoro-onnx`, `phonemizer` and `espeakng-loader` leave the dependencies, and their rows leave `docs/license-allowlist.md`.

## Consequences

- No GPL code runs inside Jarvis. The license check no longer needs a temporary exception for speech synthesis.
- **New prerequisite.** espeak-ng must be installed on every machine that speaks. `jarvis check` (P-09) will report it. A Docker image of the voice service will install the distribution's espeak-ng package next to Jarvis, as a separate program.
- **One process start per sentence.** Measured in P-04: about 45 ms per run of espeak-ng 1.52 on Windows, against about 330 ms for Kokoro to synthesize a first clause. If it ever matters, a long-running espeak-ng process fed line by line is the next step, still a separate program.
- **Punctuation.** espeak-ng drops punctuation from its phoneme output, but Kokoro uses it for prosody. Jarvis splits the text at punctuation, phonemizes the runs in one espeak-ng call, one line per run, and puts the punctuation back.
- Kokoro still has no Dutch voice. Another local voice for Dutch remains open (ADR 0005).
