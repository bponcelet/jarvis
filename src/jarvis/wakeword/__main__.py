"""`uv run python -m jarvis.wakeword <step>`: train and measure the wake word (M1-07).

Messages are for the operator (English). Steps write embeddings to `data/wakeword/`.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from jarvis.backends.speech_embedding import SpeechEmbedder
from jarvis.shared.config import ConfigError, load_config
from jarvis.shared.engines import EngineUnavailableError

DATA = Path("data") / "wakeword"
EMBEDDING_MODEL = Path("models") / "speech_embedding.onnx"
MODEL = Path("models") / "wakeword-jarvis.npz"
TRAIN_FOLDS = set(range(7))
VALIDATION_FOLDS = {7}
TEST_FOLDS = {8, 9}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jarvis.wakeword", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    synth = steps.add_parser("synthesize", help="Kokoro's voices say the word and near misses")
    synth.add_argument("--blends", type=int, default=60, help="blends of two voices to add")
    synth.add_argument("--seed", type=int, default=7)
    voice = steps.add_parser("common-voice", help="real speech from Common Voice FR (CC0)")
    voice.add_argument(
        "dataset",
        nargs="*",
        default=["scripted", "spontaneous"],
        help="scripted, spontaneous, full",
    )
    voice.add_argument("--limit", type=int, help="read only this many clips (a trial)")
    voice.add_argument(
        "--share", type=float, default=1.0, help="decode this share of the clips (full: 0.25)"
    )
    for step in (synth, voice):
        step.add_argument("--threads", type=int, default=4, help="CPU threads for embeddings")
    fit = steps.add_parser("train", help="train the model, choose its threshold, measure it")
    fit.add_argument(
        "--datasets",
        nargs="+",
        default=["full", "spontaneous"],
        help="Common Voice files to use (data/wakeword/common-voice-<name>.npz)",
    )
    fit.add_argument("--steps", type=int, default=8000)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--out", type=Path, default=MODEL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for name in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if args.step == "train":
        return _train(steps=args.steps, seed=args.seed, out=args.out, datasets=args.datasets)
    try:
        embedder = SpeechEmbedder.load(str(EMBEDDING_MODEL), threads=max(1, args.threads))
    except EngineUnavailableError as exc:
        print(f"wakeword: {exc}", file=sys.stderr)
        return 2
    if args.step == "synthesize":
        return _synthesize(embedder, blends=args.blends, seed=args.seed)
    return _common_voice(embedder, args.dataset, limit=args.limit, share=args.share)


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


def _common_voice(
    embedder: SpeechEmbedder, names: list[str], *, limit: int | None, share: float
) -> int:
    from dotenv import find_dotenv, load_dotenv

    from jarvis.wakeword import common_voice

    try:
        common_voice.check_decoder()
    except common_voice.CommonVoiceError as exc:
        print(f"wakeword: {exc}", file=sys.stderr)
        return 2
    # MDC_API_KEY, set by the operator; never printed. The first .env found from the folder
    # the command runs in upwards, not one next to the installed code.
    load_dotenv(find_dotenv(usecwd=True))
    key = os.environ.get("MDC_API_KEY", "")
    for name in names:
        dataset_id = common_voice.DATASETS.get(name, name)
        suffix = "-trial" if limit else ""
        target = DATA / f"common-voice-{name}{suffix}.npz"
        # Saved as the read goes, so that a stopped read starts again where it was.
        parts = None if limit else target.with_suffix(".parts")
        try:
            negatives = common_voice.download(
                dataset_id,
                key,
                embedder.embed,
                common_voice.decode_mp3,
                limit=limit,
                share=share,
                parts=parts,
            )
        except common_voice.CommonVoiceError as exc:
            print(f"wakeword: {exc}", file=sys.stderr)
            return 1
        negatives.save(target)
        if parts is not None:
            shutil.rmtree(parts, ignore_errors=True)
        print(
            f"{target}: {negatives.hours:.1f} h of clips (quiet around each included), "
            f"{len(negatives.starts)} clips"
        )
    return 0


def _train(*, steps: int, seed: int, out: Path, datasets: list[str]) -> int:
    """Train, choose the threshold on fold 7, measure on folds 8-9 and the test voices.

    Each Common Voice dataset gives the same share of the negatives drawn, whatever its
    size: 2.5 h of spontaneous speech weigh as much as 308 h of read sentences. Not
    compared with weighting by hours.
    """
    from jarvis.wakeword import evaluate
    from jarvis.wakeword.common_voice import Negatives
    from jarvis.wakeword.model import Training, train
    from jarvis.wakeword.synthetic import TEST_VOICES, Examples

    try:
        positives = Examples.load(DATA / "synthetic-positives.npz")
        negatives = Examples.load(DATA / "synthetic-negatives.npz")
    except OSError:
        print("wakeword: run the synthesize step first", file=sys.stderr)
        return 2
    unseen = np.isin(positives.speakers, TEST_VOICES)
    trained_negatives = ~np.isin(negatives.speakers, TEST_VOICES)
    paths = [DATA / f"common-voice-{name}.npz" for name in datasets]
    if missing := [str(path) for path in paths if not path.exists()]:
        print(f"wakeword: missing {', '.join(missing)}: run common-voice", file=sys.stderr)
        return 2
    voices = [Negatives.load(path) for path in paths]
    rng = np.random.default_rng(seed)
    try:
        draws = [negatives_.sampler(TRAIN_FOLDS, rng) for negatives_ in voices]
    except ValueError as exc:
        print(f"wakeword: {exc}", file=sys.stderr)
        return 2

    def more_negatives(count: int) -> np.ndarray:
        share = -(-count // len(draws))
        return np.concatenate([draw(share) for draw in draws])[:count]

    model = train(
        "Jarvis",
        positives.windows[~unseen],
        negatives.windows[trained_negatives],
        rng,
        more_negatives=more_negatives,
        settings=Training(steps=steps),
    )
    validation = [c for n in voices for c in n.fold(VALIDATION_FOLDS)]
    test = [c for n in voices for c in n.fold(TEST_FOLDS)]
    if validation:
        streams = [model.score(evaluate.sliding(clip)) for clip in validation]
        choice = evaluate.choose_threshold(streams)
        model.threshold = choice.threshold
        verdict = "met" if choice.met else "NOT met: the highest threshold was taken"
        print(
            f"threshold {choice.threshold}: {choice.false_wakes_per_hour:.2f} false wakes per "
            f"hour on validation over {evaluate.hours(streams):.1f} h (target "
            f"{evaluate.TARGET_FALSE_WAKES_PER_HOUR:g} {verdict})"
        )
    else:
        print("no validation clip (fold 7): threshold 0.5, chosen on nothing")
    result = evaluate.measure(model.score, positives.windows[unseen], test, model.threshold)
    near_misses = negatives.windows[~trained_negatives]
    false_near = float(np.mean(model.score(near_misses) > model.threshold))
    model.save(out)
    print(
        f"threshold {result.threshold}: {result.detected:.1%} of {int(unseen.sum())} "
        f"unseen-voice examples detected; {result.false_wakes_per_hour:.2f} false wakes per "
        f"hour over {result.hours:.1f} h of unheard Common Voice speakers; "
        f"{false_near:.1%} of the unseen voices' near misses and sentences accepted"
    )
    print(f"acceptance: {'pass' if result.passes() else 'FAIL'}; model written to {out}")
    return 0 if result.passes() else 1


if __name__ == "__main__":
    sys.exit(main())
