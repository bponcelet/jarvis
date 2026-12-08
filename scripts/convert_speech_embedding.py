"""Convert Google's speech_embedding to ONNX for the wake word (ticket M1-07, ADR 0012 note).

Google publishes the model (Kaggle `google/speech-embedding`, version 1, Apache 2.0) as a
TensorFlow 1 module that tf2onnx cannot convert: its log-mel front end runs in a TF1 loop.
So, as openWakeWord's notebook `converting_google_speech_embedding_model.ipynb` (Apache
2.0) does, the network after the front end is rebuilt in Keras and given Google's weights.
Unlike that notebook, the front end is not approximated: `jarvis.backends.speech_embedding`
computes it in numpy exactly as the model's graph does. The script checks the result
against Google's module before and after the conversion, and stops if they differ.

Run it once, from the repository root, in its own environment (TensorFlow 2.15 needs
Python 3.11; none of these packages is a Jarvis dependency). In PowerShell:

    uv run --no-project --python 3.11 --with tensorflow==2.15.1 `
        --with tensorflow-hub==0.16.1 --with tf2onnx==1.16.1 --with onnxruntime `
        --with "numpy<2" python scripts/convert_speech_embedding.py

(In bash, end the lines with \ instead of a backtick.)

It downloads Google's module (3 MB), writes `models/speech_embedding.onnx` and, for the
model tests, `models/speech_embedding.check.npz` (reference embeddings of generated
signals; no audio). About a minute after the first download of TensorFlow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from jarvis.backends.speech_embedding import (  # noqa: E402
    EMBEDDING_SIZE,
    MEL_BANDS,
    STEP_SAMPLES,
    WINDOW_FRAMES,
    WINDOW_SAMPLES,
    log_mel,
    mel_matrix,
    windows,
)

GOOGLE_MODEL = "https://tfhub.dev/google/speech_embedding/1"
TOLERANCE = 1e-3  # of the embeddings' largest value (about 40)


def check_signals() -> np.ndarray:
    """Generated test signals, 775 ms each: noise at three levels and a modulated tone."""
    rng = np.random.default_rng(0)
    noise = [rng.standard_normal(WINDOW_SAMPLES) * level for level in (0.01, 0.1, 0.5)]
    t = np.arange(WINDOW_SAMPLES) / 16_000
    tone = 0.3 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 3 * t)
    return np.stack([*noise, tone]).astype(np.float32)


def long_signal() -> np.ndarray:
    """1.975 s of a gliding tone over noise: 16 embeddings, to check the framing."""
    rng = np.random.default_rng(1)
    samples = WINDOW_SAMPLES + 15 * STEP_SAMPLES
    t = np.arange(samples) / 16_000
    glide = 0.2 * np.sin(2 * np.pi * (150 + 400 * t) * t)
    return (glide + 0.02 * rng.standard_normal(samples)).astype(np.float32)


def build(tf: object) -> object:
    """Google's network after the front end, layer for layer (openWakeWord's notebook)."""
    keras = tf.keras  # type: ignore[attr-defined]

    def activate(x: object) -> object:
        x = keras.layers.BatchNormalization()(x)
        return tf.maximum(tf.maximum(0.2 * x, x), -0.4000000059604645)  # type: ignore[attr-defined]

    def pair(x: object, filters: int) -> object:
        x = activate(keras.layers.Conv2D(filters, (1, 3), use_bias=False, padding="same")(x))
        return activate(keras.layers.Conv2D(filters, (3, 1), use_bias=False, padding="valid")(x))

    inputs = keras.Input((WINDOW_FRAMES, MEL_BANDS, 1))
    x = keras.layers.ZeroPadding2D((0, 1))(inputs)
    x = activate(keras.layers.Conv2D(24, (3, 3), use_bias=False, activation="relu")(x))
    blocks = [(24, (2, 2), "valid", 48), (48, (1, 2), "same", 72), (72, (2, 2), "valid", 96)]
    blocks.append((96, (1, 2), "valid", 96))
    for filters, pool, padding, after in blocks:
        x = pair(x, filters)
        x = keras.layers.MaxPool2D(pool, pool, padding=padding)(x)
        x = pair(x, after)
    x = pair(x, 96)
    x = keras.layers.MaxPool2D((2, 2), (2, 2), padding="valid")(x)
    x = keras.layers.Conv2D(EMBEDDING_SIZE, (3, 1), use_bias=False, padding="valid")(x)
    return keras.Model(inputs, x)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "speech_embedding.onnx")
    args = parser.parse_args()

    import onnxruntime
    import tensorflow as tf
    import tensorflow_hub as hub
    import tf2onnx

    reference = tf.signal.linear_to_mel_weight_matrix(MEL_BANDS, 257, 16_000, 60.0, 3800.0)
    mel_error = float(np.abs(mel_matrix() - reference.numpy()).max())
    print(f"mel matrix: largest difference with TensorFlow's {mel_error:.1e}")
    if mel_error > 1e-4:
        return fail("the mel matrix differs from TensorFlow's")

    google = hub.KerasLayer(GOOGLE_MODEL, trainable=False)
    model = build(tf)
    model.set_weights(google.get_weights())  # type: ignore[attr-defined]
    first = model.layers[2]  # type: ignore[attr-defined]
    weights = first.get_weights()[0]
    # Google's first layer is a "ZeroMeanConv2d" (MudpuppyLite/ZeroMeanConv2d in its graph):
    # the kernel minus its mean over the 3x3 window, per output channel. The hub layer gives
    # the raw kernel; subtract the mean here, as that layer does when it runs.
    first.set_weights([weights - weights.mean(axis=(0, 1), keepdims=True)])

    signals = check_signals()
    expected = np.stack([google(s[None]).numpy().reshape(EMBEDDING_SIZE) for s in signals])
    mels = np.stack([log_mel(s) for s in signals])[..., None]
    rebuilt = model(mels).numpy().reshape(len(signals), EMBEDDING_SIZE)  # type: ignore[operator]
    if not report("rebuilt network", rebuilt, expected):
        return fail("the rebuilt network differs from Google's module")
    long = long_signal()
    expected_long = google(long[None]).numpy().reshape(-1, EMBEDDING_SIZE)
    long_mels = windows(log_mel(long))[..., None]
    rebuilt_long = model(long_mels).numpy().reshape(-1, EMBEDDING_SIZE)  # type: ignore[operator]
    print(f"long signal: {len(expected_long)} embeddings from Google, {len(rebuilt_long)} ours")
    if rebuilt_long.shape != expected_long.shape or not report(
        "framing over 1.975 s", rebuilt_long, expected_long
    ):
        return fail("the framing differs from Google's module over a long signal")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    spec = tf.TensorSpec((None, WINDOW_FRAMES, MEL_BANDS, 1), tf.float32, name="log_mel")
    tf2onnx.convert.from_keras(model, input_signature=[spec], opset=17, output_path=str(args.out))
    session = onnxruntime.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    (output,) = session.run(None, {"log_mel": mels})
    if not report("ONNX model", np.asarray(output).reshape(len(signals), -1), expected):
        args.out.unlink()
        return fail("the ONNX model differs from Google's module")
    check = args.out.with_suffix(".check.npz")
    np.savez(check, embeddings=expected, long=expected_long)
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB) and {check.name}")
    return 0


def report(what: str, got: np.ndarray, expected: np.ndarray) -> bool:
    error = float(np.abs(got - expected).max()) / float(np.abs(expected).max())
    print(f"{what}: largest difference with Google's module {error:.1e} of the largest value")
    return error < TOLERANCE


def fail(reason: str) -> int:
    print(f"error: {reason}; nothing was written", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
