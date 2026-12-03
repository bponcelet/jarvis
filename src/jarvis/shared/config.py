"""Typed configuration (ticket M0-04).

Sources, highest priority first:

1. environment variables `JARVIS__<SECTION>__<KEY>` (e.g. `JARVIS__LLM__MODEL`);
2. the same variables in a `.env` file in the current folder;
3. the YAML file named by `JARVIS_CONFIG` (environment or `.env`),
   default `config/dev-laptop.yaml`, relative to the current folder.

Any invalid value, unknown key or unreadable file raises `ConfigError` with a
short message naming the file and each problem, so startup fails clearly.
Trying an alternative model, voice or threshold is a configuration change,
never a code change.
"""

from __future__ import annotations

import os
import re
from datetime import time
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from jarvis.shared.events import Lang

DEFAULT_CONFIG = Path("config/dev-laptop.yaml")
ENV_FILE = Path(".env")

Hardware = Literal["nvidia-cuda", "amd-rocm", "vulkan", "apple-metal", "cpu"]


class ConfigError(ValueError):
    """The configuration cannot be loaded; the message is meant for the operator."""


def _clock_time(value: Any) -> Any:
    if isinstance(value, time):
        return value
    if not isinstance(value, str):
        raise ValueError(
            'write times as quoted "HH:MM" strings; without quotes, YAML reads 21:30 as a number'
        )
    if not re.fullmatch(r"\d{2}:\d{2}", value):
        raise ValueError(f'expected "HH:MM", got {value!r}')
    return time.fromisoformat(value)  # rejects 25:99


def _http_url(value: str) -> str:
    if not re.fullmatch(r"https?://\S+", value):
        raise ValueError("must start with http:// or https://, e.g. http://localhost:11434/v1")
    return value


def _no_repeats(values: list[str]) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError("a language is listed twice")
    return values


ClockTime = Annotated[time, BeforeValidator(_clock_time)]
HttpUrl = Annotated[str, AfterValidator(_http_url)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMSettings(_Section):
    base_url: HttpUrl = "http://localhost:11434/v1"
    model: str
    context_tokens: int = Field(default=16384, gt=0)


class STTSettings(_Section):
    backend: Literal["faster-whisper", "whisper.cpp", "fake"] = "faster-whisper"
    model: str = "large-v3-turbo"


class TTSSettings(_Section):
    backend: Literal["kokoro-onnx", "fake"] = "kokoro-onnx"
    voice: str | None = None


class SpeakerIdSettings(_Section):
    backend: Literal["ecapa-onnx", "fake"] = "ecapa-onnx"
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)


class JarvisConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JARVIS__",
        env_nested_delimiter="__",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        # "ignore" so .env can hold other variables (TELEGRAM_BOT_TOKEN, JARVIS_CONFIG...);
        # unknown top-level YAML keys are rejected by load_config, sections forbid extras.
        extra="ignore",
        frozen=True,
    )

    hardware: Hardware = "cpu"
    languages: Annotated[list[Lang], AfterValidator(_no_repeats)] = Field(
        default_factory=lambda: ["fr"], min_length=1
    )
    assistant_name: str = "Jarvis"
    llm: LLMSettings
    stt: STTSettings = Field(default_factory=STTSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    speaker_id: SpeakerIdSettings = Field(default_factory=SpeakerIdSettings)
    quiet_hours: tuple[ClockTime, ClockTime] = (time(21, 30), time(7, 0))

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # First wins: environment, then .env, then the YAML file passed as init values.
        return (env_settings, dotenv_settings, init_settings)


def load_config(path: str | Path | None = None) -> JarvisConfig:
    """Load the configuration. Raises `ConfigError` with a readable message."""
    dotenv = dotenv_values(ENV_FILE) if ENV_FILE.is_file() else {}
    file = Path(
        path or os.environ.get("JARVIS_CONFIG") or dotenv.get("JARVIS_CONFIG") or DEFAULT_CONFIG
    )

    try:
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(
            f"configuration file not found: {file} (from {Path.cwd()}).\n"
            "  Set JARVIS_CONFIG to the YAML file to use (e.g. config/dev-laptop.yaml), "
            "in the environment or in .env, or run from the repository root."
        ) from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {file}:\n{exc}") from None
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{file} must contain a YAML mapping (key: value), not a {type(data)}")

    problems = [f"  - {key}: unknown key" for key in data if key not in JarvisConfig.model_fields]
    known = {key: value for key, value in data.items() if key in JarvisConfig.model_fields}
    try:
        config = JarvisConfig(**known)
    except ValidationError as exc:
        problems += _describe(exc)
    if problems:
        header = f"invalid configuration in {file} (JARVIS__* variables and .env override it):"
        raise ConfigError("\n".join([header, *problems]))
    return config


def _describe(exc: ValidationError) -> list[str]:
    lines = []
    for error in exc.errors():
        where = ".".join(str(part) for part in error["loc"]) or "(root)"
        if error["type"] == "extra_forbidden":
            detail = "unknown key"
        else:
            detail = error["msg"].removeprefix("Value error, ")
            if error["type"] != "missing":
                detail += f" (got {error['input']!r})"
        lines.append(f"  - {where}: {detail}")
    return lines
