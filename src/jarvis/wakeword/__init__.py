"""Our own wake word, "Jarvis" (ticket M1-07, ADR 0012).

A small model reads the last 16 embeddings of Google's speech embedding
(`jarvis.backends.speech_embedding`) and says whether the word was just said. It is
trained here, in steps run by hand (`uv run python -m jarvis.wakeword --help`):

1. `synthesize`: Kokoro's voices say the word and near-miss phrases (`synthetic`).
2. `common-voice`: real French speech from Common Voice, CC0 (`common_voice`).
3. `train`: fit the network (`model`), choose its threshold on validation speakers and
   measure both acceptance figures (`evaluate`); writes `models/wakeword-jarvis.npz`.

Only embeddings are written, to `data/wakeword/`; audio never leaves memory.

This is offline tooling, run by a developer. It builds the CPU backends it needs
(Kokoro, the speech embedding) directly; none holds vendor-specific code (AGENTS rule 1).
"""
