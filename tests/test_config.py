from pathlib import Path

import pytest
from pydantic import ValidationError

from jarvis.shared.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_dev_laptop_config_loads() -> None:
    cfg = load_config(ROOT / "config" / "dev-laptop.yaml")
    assert cfg.hardware == "nvidia-cuda"
    assert cfg.languages == ["fr"]
    assert cfg.speaker_id.threshold == 0.75


def test_env_overrides_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS__LLM__MODEL", "mistral-small3.2:24b")
    cfg = load_config(ROOT / "config" / "dev-laptop.yaml")
    assert cfg.llm.model == "mistral-small3.2:24b"


def test_unknown_hardware_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("hardware: quantum\nllm: {model: x}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)
