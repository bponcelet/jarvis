"""PyAV is never installed nor loaded (ticket M1-11): its wheels bundle GPL codecs."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from jarvis.backends import no_pyav

ROOT = Path(__file__).resolve().parents[2]


def test_the_lock_never_installs_pyav() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    never = "sys_platform == 'never'"
    assert {"name": "av", "marker": never} in lock["manifest"]["overrides"]
    for package in lock["package"]:
        for dependency in package.get("dependencies", []):
            if dependency["name"] == "av":
                assert dependency.get("marker") == never, package["name"]
        for extra in package.get("optional-dependencies", {}).values():
            assert all(d["name"] != "av" or d.get("marker") == never for d in extra)
    av = [p for p in lock["package"] if p["name"] == "av"]
    assert all(not p.get("wheels") for p in av)  # nothing that could be installed


def test_the_empty_module_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "av", raising=False)
    no_pyav.install()
    import av

    assert no_pyav.is_stub(av)
    with pytest.raises(RuntimeError, match="M1-11"):
        av.open("clip.mp3")  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        av.__version__  # noqa: B018


def test_a_module_already_imported_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    monkeypatch.setitem(sys.modules, "av", sentinel)
    no_pyav.install()
    assert sys.modules["av"] is sentinel


def test_faster_whisper_loads_with_the_empty_module() -> None:
    pytest.importorskip("faster_whisper", reason="needs the voice extra")
    code = (
        "import sys\n"
        "import jarvis.backends  # installs the empty module\n"
        "import faster_whisper\n"
        "from faster_whisper.utils import get_assets_path\n"
        "from jarvis.backends import no_pyav\n"
        "assert no_pyav.is_stub(sys.modules['av']), sys.modules['av']\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT, timeout=120)
