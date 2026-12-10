"""AGENTS rule 1 / ADR 0002: vendor runtimes are only imported inside `jarvis.backends`."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "jarvis"
BACKENDS = SRC / "backends"

# Top-level modules tied to a GPU vendor or to a specific inference runtime.
VENDOR_MODULES = frozenset(
    {
        "coremltools",
        "ctranslate2",
        "cupy",
        "faster_whisper",
        "jax",
        "kokoro_onnx",
        "livekit",
        "llama_cpp",
        "mlx",
        "numba",
        "onnxruntime",
        "pycuda",
        "speechbrain",
        "tensorflow",
        "torch",
        "torchaudio",
        "whisper",
    }
)


def vendor_imports(source: str) -> list[tuple[int, str]]:
    """Return (line, module) for every vendor import, including dynamic ones."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        elif (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) in {"importlib.import_module", "import_module", "__import__"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            modules = [node.args[0].value]
        found += [(node.lineno, m) for m in modules if m.split(".")[0] in VENDOR_MODULES]
    return found


def _business_files() -> list[Path]:
    return [p for p in sorted(SRC.rglob("*.py")) if BACKENDS not in p.parents]


def test_business_code_has_no_vendor_imports() -> None:
    files = _business_files()
    assert any(p.parent.name == "shared" for p in files), "scan must cover shared/"

    violations = [
        f"{path.relative_to(SRC.parent)}:{line} imports {module}"
        for path in files
        for line, module in vendor_imports(path.read_text(encoding="utf-8-sig"))
    ]
    assert violations == [], "move vendor code to jarvis/backends/:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import torch.cuda", ["torch.cuda"]),
        ("from onnxruntime import InferenceSession", ["onnxruntime"]),
        ("import importlib\nimportlib.import_module('ctranslate2')", ["ctranslate2"]),
        ("def f():\n    import faster_whisper", ["faster_whisper"]),
        ("import numpy\nfrom jarvis.shared import engines\nfrom . import x", []),
        ("import whisperx_like_but_not_vendor", []),
    ],
)
def test_scanner_detects_vendor_imports(source: str, expected: list[str]) -> None:
    assert [module for _, module in vendor_imports(source)] == expected
