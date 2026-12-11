# 0020. Speaker embeddings from WeSpeaker's ECAPA-TDNN, pretrained on VoxCeleb

- Status: Proposed (Ben's confirmation of the training data's licences is pending)
- Date: 2026-12-11

## Context

M3 recognises who speaks (technical spec, sections 3 and 5). It needs a speaker encoder that turns an utterance into a voiceprint in under 50 ms on the CPU of any machine (rule 1: nothing vendor-specific outside `backends/`), without torch in the Jarvis process. Two ways were weighed during M3's planning:

- a model pretrained on VoxCeleb, the standard speaker-recognition corpus;
- our own model trained on Common Voice (CC0), as was done for the wake word (ADR 0012).

Ben chose the pretrained model. Training our own encoder is a project in itself, and Common Voice's licence forbids re-identifying speakers.

## Decision

- **The model.** `Wespeaker/wespeaker-voxceleb-ecapa-tdnn512` from Hugging Face, the `voxceleb_ECAPA512.onnx` file.
  - It is pinned at revision `89426e111abc9ffcc40279baf808e087693c6e9b`, and its sha256 (`f901ae35…69736`) is checked at load.
  - ECAPA-TDNN with 512 channels, trained by the WeNet community's WeSpeaker on VoxCeleb2 dev, with MUSAN noise and RIR reverberation added; 192 dimensions out.
- **Running it.** `onnxruntime` runs it on the CPU (`speaker_id.threads`: 4, measured).
- **The front end** is WeSpeaker's own ONNX inference front end (`wespeaker/bin/infer_onnx.py`), rewritten in numpy:
  - Kaldi's 80-band log-mel fbank: 25 ms frames every 10 ms, a Hamming window, no dither;
  - samples at int16 scale;
  - the mean over time subtracted.
  - A committed reference, computed once by torchaudio from a generated signal, checks it.
- **Only the last `speaker_id.max_seconds` (10 s)** of an utterance are embedded, so a long utterance costs no more than 10 s. This changes "the whole utterance" in spec section 5 (step 4) and in ADR 0009's speaker step.
- **Embeddings are L2-normalised**, so the score is a cosine similarity.

## Licence analysis

| Item | Terms found (2026-12-11) | What it means for Jarvis |
| --- | --- | --- |
| The weights (Hugging Face repository) | Apache-2.0 (the repository's licence) | Allowed. Jarvis downloads them at first use and never redistributes them. |
| WeSpeaker's documentation (`docs/pretrained.md`) | "The pretrained model in WeNet follows the license of it's corresponding dataset": for VoxCeleb, CC BY 4.0, citing mm.kaist.ac.kr | Attribution is owed: `NOTICE`. |
| VoxCeleb2 (Oxford VGG's page, `vox2.html`) | "The provided VoxCeleb2 metadata is licensed under a Creative Commons Attribution-ShareAlike 4.0 International License." The audio and video are no longer distributed; they were YouTube videos, whose rights stay with their owners. A privacy notice covers the people in them. The pages read on 2026-12-11 have no "research purposes only" wording; M3's planning was told older copies of the dataset terms had it, which we did not find again | See the risk below. |
| MUSAN (OpenSLR 17), noise used in training | CC BY 4.0 | Attribution: `NOTICE`. |
| RIRS_NOISES (OpenSLR 28), reverberation used in training | Apache-2.0, as OpenSLR publishes the whole package. Its parts have their own terms: the AIR impulse responses are MIT (RWTH Aachen's page); the RWCP Sound Scene Database is "research and development use only" (OpenSLR 13); the REVERB 2014 data was given to participants under LDC's challenge licence, whose text we could not read | Attribution: `NOTICE`. RWCP's terms, and REVERB's unknown ones, apply to training data, not to anything Jarvis ships or runs; whether they reach the weights is the same open question as for VoxCeleb. Pending Ben's decision. |

**The risk.** Ben accepted a VoxCeleb-pretrained model in M3's planning, on WeSpeaker's CC BY 4.0. Two findings came afterwards, in M3-02: the ShareAlike wording on Oxford's page, and the research-only (RWCP) or unknown (REVERB) terms of part of the reverberation data. **Ben's confirmation is pending**; this ADR stays Proposed until then and is amended if he decides otherwise.
- The two sources disagree. WeSpeaker says CC BY 4.0, while Oxford's page says CC BY-SA 4.0, and only for the metadata.
- Whether model weights are an "adaptation" of the data that trained them is unsettled.
- If they were, ShareAlike would apply to whoever redistributes the weights. Jarvis does not: each household downloads them from Hugging Face.
- Neither licence is non-commercial (AGENTS rule 2). The "research purposes" wording, and the rights to the source videos, are the residual risk of every VoxCeleb-trained model.
- Before any commercial distribution, the question is asked again. The fallback below is ready for that.

## Alternative left for later

The fallback is our own encoder, trained on Common Voice (CC0), the same way as the wake word. Common Voice's platform terms forbid re-identifying speakers, so this needs its own analysis: a model that tells voices apart, trained on volunteers who did not agree to that. The `SpeakerEncoder` contract and `speaker_id.backend` make the swap a configuration change in code, but not for the household: voiceprints from one model mean nothing to another, even of the same size.

## Consequences

- **Changing the model, or the front end, means enrolling again.** Each voiceprint records the model it came from (`speaker_id.model_sha256`, M3-03); a voiceprint of another model is never compared, and Jarvis says who must enrol again. A change to the numpy front end (another normalisation, say) has the same effect with the same file, so M3-03 records a front-end version beside the sha256.
- `speaker_id.backend` is `wespeaker-onnx`; `ecapa-onnx`, the earlier name, is still read.
- `NOTICE` carries the attributions, and the licence allowlist has the model and its data.
- `jarvis eval speakers` measures the encoder on Kokoro's voices. Those numbers are a signal; the family session (M3-10) is the target.
