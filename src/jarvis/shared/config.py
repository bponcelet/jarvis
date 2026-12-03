"""Typed configuration: `config/*.yaml`, overridden by `JARVIS__...` environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

Hardware = Literal["nvidia-cuda", "amd-rocm", "vulkan", "apple-metal", "cpu"]


class LLMSettings(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    model: str
    context_tokens: int = Field(default=16384, gt=0)


class STTSettings(BaseModel):
    backend: Literal["faster-whisper", "whisper.cpp", "fake"] = "faster-whisper"
    model: str = "large-v3-turbo"


class TTSSettings(BaseModel):
    backend: Literal["kokoro-onnx", "fake"] = "kokoro-onnx"
    voice: str | None = None


class SpeakerIdSettings(BaseModel):
    backend: Literal["ecapa-onnx", "fake"] = "ecapa-onnx"
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)


class JarvisConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JARVIS__", env_nested_delimiter="__", extra="forbid"
    )

    hardware: Hardware = "cpu"
    languages: list[str] = Field(default_factory=lambda: ["fr"], min_length=1)
    assistant_name: str = "Jarvis"
    llm: LLMSettings
    stt: STTSettings = Field(default_factory=STTSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    speaker_id: SpeakerIdSettings = Field(default_factory=SpeakerIdSettings)
    quiet_hours: tuple[str, str] = ("21:30", "07:00")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment variables override the YAML file passed as init values.
        return (env_settings, init_settings)


def load_config(path: str | Path | None = None) -> JarvisConfig:
    """Load the YAML file named by `path` or `JARVIS_CONFIG` (default: config/dev-laptop.yaml)."""
    file = Path(path or os.environ.get("JARVIS_CONFIG", "config/dev-laptop.yaml"))
    data: dict[str, Any] = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    return JarvisConfig(**data)
