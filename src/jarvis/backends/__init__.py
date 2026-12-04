"""Hardware-specific engine adapters. The only place allowed to import vendor runtimes."""

from jarvis.shared.engines import EngineUnavailableError


class BackendMissingError(EngineUnavailableError):
    """The Python package of a backend is not installed (an optional extra is missing)."""
