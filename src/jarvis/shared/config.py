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
import zoneinfo
from datetime import time
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SecretStr,
    ValidationError,
    model_validator,
)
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


def _device(value: Any) -> Any:
    # Environment variables are strings: JARVIS__AUDIO__INPUT_DEVICE=24 means device 24.
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError("leave it out (or null) for the default device; '' is not a name")
        if value.isdigit():
            return int(value)
    return value


def _no_repeats(values: list[str]) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError("a language is listed twice")
    return values


def _timezone(value: str) -> str:
    try:
        zoneinfo.ZoneInfo(value)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown time zone {value!r}, e.g. Europe/Brussels") from None
    return value


# Written back as "HH:MM", as it is read: a plugin's process reads its configuration from
# the JSON dump (M2-07: "21:30:00" stopped the reminders plugin at its start).
ClockTime = Annotated[
    time,
    BeforeValidator(_clock_time),
    PlainSerializer(lambda v: v.strftime("%H:%M"), when_used="json"),
]
DeviceSpec = Annotated[int | str | None, BeforeValidator(_device)]
HttpUrl = Annotated[str, AfterValidator(_http_url)]


def _domain(value: str) -> str:
    label = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
    if not re.fullmatch(rf"{label}(?:\.{label})+", value):
        raise ValueError(
            f"{value!r} is no domain (lower case, e.g. example.com; punycode for others)"
        )
    return value


Domain = Annotated[str, AfterValidator(_domain)]
# A child's web search never shows these sites, nor their subdomains (M3-09): a short
# backstop beside SearXNG's strict safe search, which filters most; not a protection on
# its own. Setting `tools.web_search_blocked` replaces this list. Never import an outside
# list without checking its licence first.
CHILD_BLOCKED = (
    "pornhub.com",
    "xvideos.com",
    "xnxx.com",
    "xhamster.com",
    "redtube.com",
    "youporn.com",
    "onlyfans.com",
    "chaturbate.com",
    "4chan.org",
)


_DURATION = re.compile(r"-?(\d+(\.\d+)?(ns|us|ms|s|m|h))+")
_SECONDS = re.compile(r"-?\d+")


def _keep_alive(value: Any) -> int | str | None:
    """Seconds as a number, or a duration with its unit, as Ollama reads `keep_alive`."""
    if value is None or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if _SECONDS.fullmatch(text):
            return int(text)
        if _DURATION.fullmatch(text):
            return text
    raise ValueError('seconds (-1: always) or a duration with its unit, such as "30m" or "2h"')


KeepAlive = Annotated[int | str | None, BeforeValidator(_keep_alive)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMSettings(_Section):
    """Chat model behind an OpenAI-compatible API (ticket P-03). Switching models or
    servers is a change here only: Ollama on the laptop, any compatible server later."""

    backend: Literal["openai-compatible", "fake"] = "openai-compatible"
    base_url: HttpUrl = "http://localhost:11434/v1"
    model: str
    # Ollama's OpenAI-compatible API ignores it: Ollama's own OLLAMA_CONTEXT_LENGTH decides,
    # and `jarvis check` says when the two differ (M1-04).
    context_tokens: int = Field(default=16384, gt=0)
    # How long Ollama keeps the model loaded after a request: seconds (negative: always) or
    # a duration with its unit ("30m", "1h30m"). Ollama's default, 5 minutes, makes the
    # first question after a pause wait 25 s for the model to load again (M1-04). None:
    # not sent, for servers other than Ollama. A number given as text ("-1" from an
    # environment variable) is sent as a number: Ollama refuses a duration without unit.
    keep_alive: KeepAlive = -1
    # Longest wait for the server, per read: the first request after a while may have to
    # load the model into memory (about 15 GB from disk).
    request_timeout_s: float = Field(default=120.0, gt=0)
    # Mistral recommends 0.15 for Small 3.2; at 0.4 it often announced an action in words
    # instead of calling the tool (P-05: 5 calls out of 12, against 10 at 0.15).
    temperature: float = Field(default=0.15, ge=0.0, le=2.0)
    # Nucleus sampling; None leaves the model's own default (Qwen and Gemma: 0.95).
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    # "off": no hidden reasoning before the answer (Qwen3.6 thinks by default, seconds a
    # turn); "default": the model's own behaviour. Ignored by models that never think.
    reasoning: Literal["off", "default"] = "off"


class STTSettings(_Section):
    """Speech-to-text (ticket P-02). The device follows `hardware`: the GPU for nvidia-cuda
    (CPU fallback with a warning), the CPU otherwise until whisper.cpp exists."""

    backend: Literal["faster-whisper", "whisper.cpp", "fake"] = "faster-whisper"
    # faster-whisper: a model name on Hugging Face (downloaded once) or a local folder.
    model: str = "large-v3-turbo"
    # CTranslate2 compute types on the GPU and on the CPU. int8_float16 was the fastest on
    # the RTX 5090 (about 220 ms for 5 s of French, against 260-300 ms for float16 or int8).
    compute_type: str = Field(default="int8_float16", min_length=1)
    cpu_compute_type: str = Field(default="int8", min_length=1)
    # 1 is greedy decoding. 5 cost about 40 ms more for the same text on the laptop.
    beam_size: int = Field(default=1, ge=1, le=10)
    # Drop non-speech before decoding (Silero VAD, MIT): Whisper invents text on silence.
    vad_filter: bool = True
    # Where models are downloaded; None is the Hugging Face cache.
    model_dir: str | None = None
    # Transcribe while the person speaks (ADR 0009); false waits for the end, as in P-02.
    # Pauses are always found with the voice filter, whatever vad_filter says.
    incremental: bool = True
    # Seconds of new audio between two background passes.
    pass_interval_s: float = Field(default=1.0, ge=0.25, le=10.0)
    # Silence inside an utterance at which text is committed (never cuts a word).
    commit_pause_s: float = Field(default=0.3, ge=0.1, le=2.0)
    # Below this confidence (Whisper's mean token probability), Jarvis asks again instead
    # of answering (M1-14). Kokoro and Windows voices in a generated room: questions 0.83
    # to 0.99 (0.67 with reverberation); the name alone made up as "J'ai revu." 0.50 to
    # 0.56; speech played backwards 0.31 to 0.47. Tune with `stt_confidence` in the turn
    # log. 0: off.
    min_confidence: float = Field(default=0.6, ge=0.0, lt=1.0)


class TTSSettings(_Section):
    """Speech synthesis (ticket P-04, ADR 0011): Kokoro-82M in ONNX on the CPU, with the
    phonemes from the espeak-ng program."""

    backend: Literal["kokoro-onnx", "fake"] = "kokoro-onnx"
    # Kokoro voice for its own language (prefix "f": French); None: ff_siwis for French.
    voice: str | None = None
    # Hugging Face repository (Apache-2.0) and model file; voices come from the same one.
    model: str = "onnx-community/Kokoro-82M-v1.0-ONNX"
    model_file: str = "onnx/model_quantized.onnx"
    model_dir: str | None = None  # None: the Hugging Face cache
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    # CPU threads for the model. 8 beats every core on hybrid processors (P-04 measurement).
    cpu_threads: int = Field(default=8, ge=1, le=64)
    # espeak-ng program; None: found on the PATH or in its default Windows folder.
    espeak_path: str | None = None


def _speaker_backend(value: object) -> object:
    # The name before M3-02: still read, so older configuration files keep working.
    return "wespeaker-onnx" if value == "ecapa-onnx" else value


class SpeakerIdSettings(_Section):
    """Speaker identification (M3): WeSpeaker's ECAPA-TDNN in ONNX on the CPU (M3-02,
    ADR 0020), from Hugging Face at a pinned revision whose file is checked by sha256."""

    backend: Annotated[Literal["wespeaker-onnx", "fake"], BeforeValidator(_speaker_backend)] = (
        "wespeaker-onnx"
    )
    # A profile's score (the mean of its 3 best cosines) must reach this. Provisional
    # (M3-04): on households of 4 Kokoro voices, 0.65 recognises 99.5% of members' clean
    # samples and takes 0.15% of strangers for one (0.75: 80.2% / 0.00%); with white
    # noise at 10 dB it recognises 6.1%, the rest are guests. The family session
    # (`jarvis eval speakers --live`) calibrates it on real voices.
    threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    model: str = "Wespeaker/wespeaker-voxceleb-ecapa-tdnn512"
    model_revision: str = "89426e111abc9ffcc40279baf808e087693c6e9b"
    model_file: str = "voxceleb_ECAPA512.onnx"
    model_sha256: str = "f901ae3571912bad4e11e157744cb8b7d77a0b46923b83c410bdbb6c77d69736"
    model_dir: str | None = None  # None: the Hugging Face cache
    # CPU threads: 4 embed 10 s in 36 ms on the laptop, 2 take 57 (M3-02 measurement).
    threads: int = Field(default=4, ge=1, le=16)
    # Only the end of a long utterance is embedded: 30 s cost no more than 10 s.
    max_seconds: float = Field(default=10.0, gt=0.5, le=60.0)
    # A profile whose score is within `margin` of another's is not told apart from it
    # (M3-04); enrolment warns when a sample is that close to another member (M3-03).
    # Provisional until M3-04 calibrates it.
    margin: float = Field(default=0.1, ge=0.0, le=1.0)
    # A turn with less speech than this is not identified ("oui", "stop"): a guest's.
    min_turn_speech_s: float = Field(default=1.0, ge=0.0, le=10.0)
    # Enrolment (M3-03). A sample must score at least `enrol_threshold` against the
    # person's other samples: loose on purpose, it catches someone else reading, not a
    # voice that varies. On Kokoro voices (M3-03), at 0.5 no clean same-voice pair is
    # refused and 1.0% of other-voice pairs pass; at 0.75 a third of same-voice pairs
    # fail. A voice that passes is caught by the too-close warning (`margin`) only if the
    # other person was enrolled before.
    enrol_threshold: float = Field(default=0.5, ge=-1.0, le=1.0)
    enrol_samples: int = Field(default=5, ge=2, le=20)  # sentences read per enrolment
    max_voiceprints: int = Field(default=10, ge=2, le=50)  # the oldest beyond are dropped
    min_speech_s: float = Field(default=1.5, gt=0.0, le=10.0)  # speech per sample
    # Speech quieter than this (RMS of its frames, dB below full scale) is too quiet.
    min_speech_dbfs: float = Field(default=-45.0, ge=-90.0, le=0.0)

    @model_validator(mode="after")
    def _enrolment_fits(self) -> SpeakerIdSettings:
        if self.enrol_samples > self.max_voiceprints:
            raise ValueError("speaker_id.enrol_samples cannot exceed speaker_id.max_voiceprints")
        return self


class AudioSettings(_Section):
    """Sound card and push-to-talk (ticket P-01). `uv run jarvis devices` lists the choices."""

    # Host API (Windows: wasapi, mme, directsound, wdm-ks; Linux: alsa), matched on part of
    # its name; None is the system default. Every device appears once per host API.
    host_api: str | None = None
    # Device index, or part of its name within host_api; None is the host API's default.
    input_device: DeviceSpec = None
    output_device: DeviceSpec = None
    # pynput key name (ctrl_r, alt_gr, f8, scroll_lock...) or a single character.
    push_to_talk_key: str = Field(default="ctrl_r", pattern=r"^([a-z][a-z0-9_]*|.)$")
    min_utterance_s: float = Field(default=0.3, ge=0.0)  # shorter presses are ignored as taps
    max_utterance_s: float = Field(default=30.0, gt=0.0)  # longer recordings are cut
    # Audio kept from just before the press, so a word started with the press is not clipped.
    pre_roll_s: float = Field(default=0.2, ge=0.0, le=2.0)
    # How an utterance ends (M1-06). push_to_talk: hold the key, release it at the end.
    # voice: a tap (or the wake word, M1-07) opens listening, and the utterance ends
    # after end_silence_s without speech. min_utterance_s then counts the speech, and
    # max_utterance_s the time since the tap.
    mode: Literal["push_to_talk", "voice"] = "push_to_talk"
    vad: Literal["silero", "fake"] = "silero"  # voice activity detection, on the CPU
    end_silence_s: float = Field(default=0.5, gt=0.0, le=5.0)
    vad_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)  # speech probability
    # After the tap, listening closes if no speech starts within this time.
    listen_timeout_s: float = Field(default=5.0, gt=0.0)
    # voice: after an answer, listening stays open this long without the key (M1-09); 0: off.
    follow_up_s: float = Field(default=8.0, ge=0.0)
    # voice: speech over Jarvis for this long interrupts it (M1-08); 0: only the key does.
    barge_in_s: float = Field(default=0.3, ge=0.0, le=2.0)
    # How much louder than Jarvis's own voice at the microphone the person must be.
    barge_in_margin: float = Field(default=2.0, gt=1.0)
    # Removes Jarvis's own voice from the microphone on loudspeakers (M1-13, ADR
    # 0016): livekit needs the `aec` extra; off with a headset.
    echo_cancellation: Literal["off", "livekit", "fake"] = "off"

    @model_validator(mode="after")
    def _durations(self) -> AudioSettings:
        if self.min_utterance_s >= self.max_utterance_s:
            raise ValueError("min_utterance_s must be lower than max_utterance_s")
        if self.mode == "voice" and self.listen_timeout_s >= self.max_utterance_s:
            raise ValueError("listen_timeout_s must be lower than max_utterance_s")
        if self.mode == "voice" and self.follow_up_s >= self.max_utterance_s:
            raise ValueError("follow_up_s must be lower than max_utterance_s")
        if 0 < self.follow_up_s < 1:
            raise ValueError("follow_up_s must be 0 (off) or at least 1 s")
        return self


class WakeWordSettings(_Section):
    """Our own wake word (ticket M1-07): the name opens listening, as a tap does.

    Needs `audio.mode: voice` (the voice ends the question). The key still works.
    """

    enabled: bool = False
    # Written by `python -m jarvis.wakeword train`; models/ is never committed.
    model_path: str = Field(default="models/wakeword-jarvis.npz", min_length=1)
    # Written by scripts/convert_speech_embedding.py.
    embedding_path: str = Field(default="models/speech_embedding.onnx", min_length=1)
    # None: the threshold chosen in training (at most 0.5 false wakes per hour there).
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    # Audio kept from before the frame that heard the name: the name and what follows it.
    pre_roll_s: float = Field(default=1.2, ge=0.0, le=2.0)
    # The name alone: after this long without speech, Jarvis answers "Oui ?" (wake.ack)
    # and listens for the question as in a follow-up window.
    reply_after_s: float = Field(default=1.0, gt=0.0, le=5.0)


class HouseholdSettings(_Section):
    """The household (ticket P-05). Its coordinates are personal data: keep them out of the
    repository, in `.env` (`JARVIS__HOUSEHOLD__LATITUDE=50.85`). Two decimals (about 1 km)
    are enough for the weather, and only those leave the house."""

    timezone: Annotated[str, AfterValidator(_timezone)] = "Europe/Brussels"
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    # When Jarvis keeps quiet (start, end; may span midnight). A household setting since
    # M2-07, so that the reminders plugin may read it.
    quiet_hours: tuple[ClockTime, ClockTime] = (time(21, 30), time(7, 0))

    @model_validator(mode="after")
    def _both_coordinates(self) -> HouseholdSettings:
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("set both latitude and longitude, or neither")
        return self


class TimerSettings(_Section):
    """A finished timer rings every `ring_interval_s` until "stop", at most `ring_timeout_s`."""

    ring_interval_s: float = Field(default=10.0, ge=2.0)
    ring_timeout_s: float = Field(default=300.0, gt=0)
    # A reminder (M2-07) is said, then once more after this long without "merci".
    reminder_repeat_s: float = Field(default=300.0, ge=10.0, le=3600.0)  # `answerable_s`

    @model_validator(mode="after")
    def _rings_at_least_once(self) -> TimerSettings:
        if self.ring_timeout_s < self.ring_interval_s:
            raise ValueError("ring_timeout_s must be at least ring_interval_s")
        return self


class ToolSettings(_Section):
    """Tools (tickets P-05, M2-01)."""

    searxng_url: HttpUrl = "http://localhost:8888"  # compose.yaml; off: web search says so
    web_search_blocked: tuple[Domain, ...] = Field(default=CHILD_BLOCKED, max_length=200)
    weather_url: HttpUrl = "https://api.open-meteo.com/v1/forecast"  # evals: a local world
    # The model is offered at most this many tools per turn, chosen by similarity among
    # those `policy` offers (ADR 0004): small local models err less with a short list. Up
    # to it every tool is offered, so the prompt and the model's cache stay (M2-05).
    max_per_turn: int = Field(default=20, ge=1, le=32)  # ADR 0004, amended in M2-07
    # "none": beyond `max_per_turn`, the tools sharing the most words with the request
    # (M2-05), and a warning.
    embedder: Literal["onnx", "none"] = "onnx"
    # multilingual-e5-small (MIT) in ONNX, from Hugging Face; fp32 runs on any CPU.
    embedder_model: str = "intfloat/multilingual-e5-small"
    embedder_file: str = "onnx/model.onnx"
    embedder_tokenizer: str = "onnx/tokenizer.json"
    embedder_query_prefix: str = "query: "
    embedder_passage_prefix: str = "passage: "
    embedder_dir: str | None = None  # None: the Hugging Face cache
    # Few threads: the wake word and the voice detector run on the CPU at the same time.
    embedder_threads: int = Field(default=2, ge=1, le=16)
    # Each stdio plugin runs in, and keeps its data in, <plugin_data_dir>/<id>/ (ADR 0018);
    # relative to the folder Jarvis runs from; data/ is never committed.
    plugin_data_dir: str = Field(default="data/plugins", min_length=1)


class TurnLogSettings(_Section):
    """Every turn of `jarvis talk`, with its timings (ticket P-08). Conversation data:
    kept `retention_days` (technical spec, section 12), then removed at startup."""

    path: str = Field(default="data/turns.jsonl", min_length=1)  # data/ is never committed
    retention_days: int = Field(default=30, ge=1, le=365)


class TrialLogSettings(_Section):
    """Failures noted by voice, "Jarvis, note que ça n'a pas marché" (ticket P-08)."""

    path: str = Field(default="data/trial-log.md", min_length=1)  # data/ is never committed


class PersonalitySettings(_Section):
    """Personality core (ticket P-07): who Jarvis is, before the rules of the language."""

    # Markdown file, relative to the folder Jarvis runs from.
    core_path: str = Field(default="personality/core.md", min_length=1)


class MemorySettings(_Section):
    """Simple memory (ticket P-06): facts the family asked Jarvis to remember."""

    # SQLite file, relative to the folder Jarvis runs from; data/ is never committed.
    db_path: str = Field(default="data/memory.sqlite3", min_length=1)


class ConversationSettings(_Section):
    """The earlier turns sent back to the model (M3-04).

    A speaker's history grows to `history_turns`, then is cut back to the last `trim_to`
    at once: between two cuts the start of the prompt does not change, so the model
    server keeps it cached. A speaker's thread with no turn for `idle_reset_s` (0: never)
    starts again, whatever the count. 4 then 3 sends at most the 4 turns sent before
    M3-04, until its latency measurements (4, 8 and 12 turns) choose the default.
    """

    history_turns: int = Field(default=4, ge=2)
    trim_to: int = Field(default=3, ge=1)
    idle_reset_s: float = Field(default=600.0, ge=0.0)

    @model_validator(mode="after")
    def _trim_below_the_length(self) -> ConversationSettings:
        if self.trim_to >= self.history_turns:
            raise ValueError("conversation.trim_to must be lower than conversation.history_turns")
        return self


class DatabaseSettings(_Section):
    """The household database (M3-01): profiles, voiceprints, permissions, the action log
    and approvals. SQLite now; PostgreSQL later by this string alone (ADR 0019). A
    PostgreSQL URL can carry a password: the string is a secret, never logged. A relative
    SQLite path is relative to the folder Jarvis runs from; data/ is never committed."""

    url: SecretStr = SecretStr("sqlite:///data/household.sqlite3")
    # Where `jarvis profile export` writes; `erase` deletes the person's files there.
    exports_dir: str = Field(default="data/exports", min_length=1)
    # The action log's lines are kept this long, then removed at startup (M3-05).
    action_log_days: int = Field(default=365, ge=1, le=3650)


def _empty_is_none(value: Any) -> Any:
    """`JARVIS__TELEGRAM__TOKEN=` left empty in `.env`: no bot, not a bot at `/bot/`.
    Never a check of the token's format: an error would print the value."""
    if isinstance(value, str):  # pasted with spaces: trimmed
        return value.strip() or None
    return value


class TelegramSettings(_Section):
    """The household's private Telegram bot (M3-08, ADR 0021): it links accounts and
    carries the parents' approvals. Without a token, Jarvis runs without it. The token
    is `JARVIS__TELEGRAM__TOKEN` in `.env`, a secret: never in the repository or a log."""

    token: Annotated[SecretStr | None, BeforeValidator(_empty_is_none)] = None
    # How long Telegram holds a long poll open when nothing comes (`getUpdates`).
    poll_timeout_s: int = Field(default=30, ge=1, le=50)


class JarvisConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JARVIS__",
        env_nested_delimiter="__",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        # "ignore" so .env can hold other variables (JARVIS_CONFIG...);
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
    audio: AudioSettings = Field(default_factory=AudioSettings)
    wake_word: WakeWordSettings = Field(default_factory=WakeWordSettings)
    household: HouseholdSettings = Field(default_factory=HouseholdSettings)
    timers: TimerSettings = Field(default_factory=TimerSettings)
    tools: ToolSettings = Field(default_factory=ToolSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    conversation: ConversationSettings = Field(default_factory=ConversationSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    personality: PersonalitySettings = Field(default_factory=PersonalitySettings)
    turn_log: TurnLogSettings = Field(default_factory=TurnLogSettings)
    trial_log: TrialLogSettings = Field(default_factory=TrialLogSettings)

    @model_validator(mode="after")
    def _wake_word_needs_the_voice(self) -> JarvisConfig:
        if self.wake_word.enabled and self.audio.mode != "voice":
            raise ValueError(
                "wake_word.enabled needs audio.mode: voice (the voice ends the question)"
            )
        return self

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
    names = {name.upper() for name in (*os.environ, *dotenv)}  # pydantic ignores case
    if "JARVIS__QUIET_HOURS" in names:
        # Moved under household in M2-07: never silently ignored.
        raise ConfigError("JARVIS__QUIET_HOURS is now JARVIS__HOUSEHOLD__QUIET_HOURS")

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

    if "quiet_hours" in data:  # a top-level key before M2-07: now `household.quiet_hours`
        household = dict(data.get("household") or {})
        if "quiet_hours" in household:
            raise ConfigError(f"{file}: quiet_hours is set twice; keep household.quiet_hours only")
        household["quiet_hours"] = data.pop("quiet_hours")
        data["household"] = household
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
