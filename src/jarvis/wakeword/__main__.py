"""`uv run python -m jarvis.wakeword <step>`: prepare the wake word's training data (M1-07).

Messages are for the operator (English). Steps write embeddings to `data/wakeword/`.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

from jarvis.backends.speech_embedding import SpeechEmbedder
from jarvis.shared.config import ConfigError, load_config
from jarvis.shared.engines import EngineUnavailableError

DATA = Path("data") / "wakeword"
EMBEDDING_MODEL = Path("models") / "speech_embedding.onnx"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jarvis.wakeword", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    synth = steps.add_parser("synthesize", help="Kokoro's voices say the word and near misses")
    synth.add_argument("--blends", type=int, default=60, help="blends of two voices to add")
    synth.add_argument("--seed", type=int, default=7)
    voice = steps.add_parser("common-voice", help="real speech from Common Voice FR (CC0)")
    voice.add_argument(
        "dataset", nargs="*", default=["scripted", "spontaneous"], help="scripted, spontaneous"
    )
    voice.add_argument("--limit", type=int, help="read only this many clips (a trial)")
    for step in (synth, voice):
        step.add_argument("--threads", type=int, default=4, help="CPU threads for embeddings")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for name in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.WARNING)

    try:
        embedder = SpeechEmbedder.load(str(EMBEDDING_MODEL), threads=max(1, args.threads))
    except EngineUnavailableError as exc:
        print(f"wakeword: {exc}", file=sys.stderr)
        return 2
    if args.step == "synthesize":
        return _synthesize(embedder, blends=args.blends, seed=args.seed)
    return _common_voice(embedder, args.dataset, limit=args.limit)


def _synthesize(embedder: SpeechEmbedder, *, blends: int, seed: int) -> int:
    from jarvis.backends.kokoro import KokoroSynthesizer
    from jarvis.wakeword import synthetic

    try:
        config = load_config()
        kokoro = KokoroSynthesizer.load(config.tts)
    except (ConfigError, EngineUnavailableError) as exc:
        print(f"wakeword: {exc}", file=sys.stderr)
        return 2
    rng = np.random.default_rng(seed)
    phrases = synthetic.load_phrases("fr")
    positives, negatives = synthetic.examples(kokoro, embedder.embed, phrases, rng, blends=blends)
    positives.save(DATA / "synthetic-positives.npz")
    negatives.save(DATA / "synthetic-negatives.npz")
    print(f"{len(positives.windows)} positive and {len(negatives.windows)} negative windows")
    return 0


def _common_voice(embedder: SpeechEmbedder, names: list[str], *, limit: int | None) -> int:
    from dotenv import load_dotenv

    from jarvis.wakeword import common_voice

    try:
        common_voice.check_decoder()
    except common_voice.CommonVoiceError as exc:
        print(f"wakeword: {exc}", file=sys.stderr)
        return 2
    load_dotenv()  # MDC_API_KEY, set by the operator; never printed
    key = os.environ.get("MDC_API_KEY", "")
    for name in names:
        dataset_id = common_voice.DATASETS.get(name, name)
        try:
            negatives = common_voice.download(
                dataset_id, key, embedder.embed, common_voice.decode_mp3, limit=limit
            )
        except common_voice.CommonVoiceError as exc:
            print(f"wakeword: {exc}", file=sys.stderr)
            return 1
        suffix = "-trial" if limit else ""
        target = DATA / f"common-voice-{name}{suffix}.npz"
        negatives.save(target)
        print(f"{target}: {negatives.hours:.1f} h of speech, {len(negatives.starts)} clips")
    return 0


if __name__ == "__main__":
    sys.exit(main())
