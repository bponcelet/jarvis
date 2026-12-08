"""An empty `av` module for faster-whisper, so that PyAV is never loaded (ADR 0015, M1-11).

faster-whisper imports PyAV when it loads, to decode audio files. PyAV's wheels bundle
FFmpeg built with libx264 and libx265 (GPL-2.0-or-later); loaded into Jarvis's process,
they would break AGENTS rule 2 (GPL only as a separate service). Jarvis never decodes
files with faster-whisper: it always passes numpy arrays. So PyAV is not installed
(`[tool.uv] override-dependencies`) and faster-whisper gets this module instead.

Any attribute of the module raises `PyAVUnavailableError`, an `AttributeError`: probes
such as `hasattr(av, ...)` or `getattr(av, ..., None)` see nothing, and `from av import
X` raises `ImportError`, so libraries that treat PyAV as optional fall back quietly.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types
import warnings

STUB_MARK = "__jarvis_no_pyav__"


class PyAVUnavailableError(AttributeError):
    """PyAV is not part of Jarvis; raised by any use of the empty `av` module."""


class _NoPyAV(types.ModuleType):
    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        raise PyAVUnavailableError(
            f"PyAV is not part of Jarvis (its wheels bundle GPL codecs, ADR 0015, M1-11): "
            f"av.{name} is unavailable. Give faster-whisper numpy arrays, not files."
        )


def install() -> None:
    """Make `import av` give the empty module; warn if a real PyAV is already loaded."""
    current = sys.modules.get("av")
    if current is not None:
        if not is_stub(current):
            warnings.warn(
                "PyAV is already loaded, with its GPL codecs (ADR 0015): run "
                "`uv sync` to remove it from this environment",
                RuntimeWarning,
                stacklevel=2,
            )
        return
    stub = _NoPyAV("av", __doc__)
    stub.__spec__ = importlib.machinery.ModuleSpec("av", None)  # find_spec must not raise
    setattr(stub, STUB_MARK, True)
    sys.modules["av"] = stub


def is_stub(module: object) -> bool:
    return bool(getattr(module, STUB_MARK, False))
