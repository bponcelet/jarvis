"""Hardware-specific engine adapters. The only place allowed to import vendor runtimes."""

from jarvis.backends.no_pyav import install as _no_pyav
from jarvis.shared.engines import EngineUnavailableError

# faster-whisper imports PyAV, which is not installed: it gets an empty module, whichever
# backend loads first (ticket M1-11).
_no_pyav()


class BackendMissingError(EngineUnavailableError):
    """The Python package of a backend is not installed (an optional extra is missing)."""
