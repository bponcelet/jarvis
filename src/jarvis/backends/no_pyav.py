"""An empty `av` module for faster-whisper, so that PyAV is never loaded (ticket M1-11).

faster-whisper imports PyAV when it loads, to decode audio files. PyAV's wheels bundle
FFmpeg built with libx264 and libx265 (GPL-2.0-or-later); loaded into Jarvis's process,
they would break AGENTS rule 2 (GPL only as a separate service). Jarvis never decodes
files with faster-whisper: it always passes numpy arrays. So PyAV is not installed
(`[tool.uv] override-dependencies`) and faster-whisper gets this module instead.
"""

from __future__ import annotations

import sys
import types
from typing import NoReturn

STUB_MARK = "__jarvis_no_pyav__"


class _NoPyAV(types.ModuleType):
    def __getattr__(self, name: str) -> NoReturn:
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError(
            f"PyAV is not part of Jarvis (its wheels bundle GPL codecs, ticket M1-11): "
            f"av.{name} is unavailable. Give faster-whisper numpy arrays, not files."
        )


def install() -> None:
    """Make `import av` give the empty module, unless PyAV was already imported."""
    if "av" in sys.modules:
        return
    stub = _NoPyAV("av", __doc__)
    setattr(stub, STUB_MARK, True)
    sys.modules["av"] = stub


def is_stub(module: object) -> bool:
    return bool(getattr(module, STUB_MARK, False))
