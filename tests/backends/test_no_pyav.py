"""PyAV is never installed nor loaded (ADR 0015, M1-11): its wheels bundle GPL codecs."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import pytest

from jarvis.backends import no_pyav

ROOT = Path(__file__).resolve().parents[2]
NEVER = "sys_platform == 'never'"


def test_the_lock_never_installs_pyav() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    overrides = [(o["name"], o.get("marker")) for o in lock["manifest"]["overrides"]]
    assert ("av", NEVER) in overrides
    # The never-true marker is what keeps PyAV out: the lock still lists its source.
    for package in lock["package"]:
        for dependency in package.get("dependencies", []):
            if dependency["name"] == "av":
                assert dependency.get("marker") == NEVER, package["name"]
        for extra in package.get("optional-dependencies", {}).values():
            assert all(d["name"] != "av" or d.get("marker") == NEVER for d in extra)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.delitem(sys.modules, "av", raising=False)
    no_pyav.install()
    return sys.modules["av"]


def test_the_empty_module_says_why(stub: object) -> None:
    import av

    assert av is stub and no_pyav.is_stub(av)
    with pytest.raises(no_pyav.PyAVUnavailableError, match="M1-11"):
        av.open("clip.mp3")  # type: ignore[attr-defined]


def test_optional_pyav_probes_fall_back_quietly(stub: object) -> None:
    assert not hasattr(stub, "logging")
    assert getattr(stub, "AudioFrame", None) is None
    with pytest.raises(ImportError):
        from av import AudioFrame  # type: ignore[attr-defined]  # noqa: F401
    assert importlib.util.find_spec("av") is not None  # does not raise


def test_a_real_pyav_already_loaded_is_left_alone_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    monkeypatch.setitem(sys.modules, "av", sentinel)
    with pytest.warns(RuntimeWarning, match="uv sync"):
        no_pyav.install()
    assert sys.modules["av"] is sentinel


def test_installing_twice_keeps_the_empty_module_silently(stub: object) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        no_pyav.install()
    assert sys.modules["av"] is stub


def test_faster_whisper_loads_with_the_empty_module() -> None:
    pytest.importorskip("faster_whisper", reason="needs the voice extra")
    code = (
        "import sys, warnings\n"
        "warnings.simplefilter('error')\n"
        "import jarvis.backends  # installs the empty module\n"
        "import faster_whisper\n"
        "from faster_whisper.utils import get_assets_path\n"
        "from jarvis.backends import no_pyav\n"
        "assert no_pyav.is_stub(sys.modules['av']), sys.modules['av']\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT, timeout=120)
