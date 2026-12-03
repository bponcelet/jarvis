"""Command-line entry point (`uv run jarvis`)."""

import os
from pathlib import Path

import pytest

from jarvis.__main__ import main
from jarvis.shared.i18n import t

DEV_LAPTOP = Path(__file__).resolve().parents[1] / "config" / "dev-laptop.yaml"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in list(os.environ):
        if name.upper().startswith("JARVIS"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_cli_points_to_tickets(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("JARVIS_CONFIG", str(DEV_LAPTOP))
    assert main(["check"]) == 1
    assert "docs/tickets/prototype.md" in capsys.readouterr().out


def test_invalid_config_stops_startup_with_a_clear_message(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    bad = isolated / "bad.yaml"
    bad.write_text("hardware: quantum\nllm: {model: x}\n", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG", str(bad))

    assert main(["run"]) == 2
    err = capsys.readouterr().err
    assert "hardware" in err and "quantum" in err
    assert "Traceback" not in err


def test_startup_sets_message_fallback_to_first_language(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = isolated / "en-first.yaml"
    config.write_text("languages: [en, fr]\nllm: {model: x}\n", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG", str(config))

    main(["check"])
    assert t("memory.saved", "nl") == "Got it."


def test_missing_config_stops_startup(capsys) -> None:  # type: ignore[no-untyped-def]
    assert main(["check"]) == 2
    assert "JARVIS_CONFIG" in capsys.readouterr().err
