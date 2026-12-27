"""Typed configuration: YAML file, `.env` and environment variables (ticket M0-04)."""

import os
from datetime import time
from pathlib import Path

import pytest

from jarvis.shared.config import ENV_FILE, ConfigError, JarvisConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
DEV_LAPTOP = ROOT / "config" / "dev-laptop.yaml"
MINIMAL = "llm: {model: test-model}\n"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run each test in an empty folder, ignoring the developer's `.env` and JARVIS* variables."""
    for name in list(os.environ):
        if name.upper().startswith("JARVIS"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    # These tests read the `.env` of the empty folder (the conftest turns `.env` off).
    monkeypatch.setitem(JarvisConfig.model_config, "env_file", ENV_FILE)
    return tmp_path


def _write(folder: Path, text: str, name: str = "jarvis.yaml") -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def _error(folder: Path, yaml_text: str) -> str:
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(folder, yaml_text))
    return str(excinfo.value)


# --- Loading ----------------------------------------------------------------------------


def test_dev_laptop_config_loads() -> None:
    cfg = load_config(DEV_LAPTOP)

    assert cfg.hardware == "nvidia-cuda"
    assert cfg.languages == ["fr"]
    assert cfg.speaker_id.backend == "wespeaker-onnx" and cfg.speaker_id.threshold == 0.65
    assert cfg.household.quiet_hours == (time(21, 30), time(7, 0))


def test_jarvis_config_selects_the_file(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_CONFIG", str(_write(isolated, "llm: {model: chosen}\n")))
    assert load_config().llm.model == "chosen"


def test_env_overrides_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS__LLM__MODEL", "qwen3.6:27b")
    monkeypatch.setenv("JARVIS__LANGUAGES", '["fr", "en"]')
    cfg = load_config(DEV_LAPTOP)

    assert cfg.llm.model == "qwen3.6:27b"
    assert cfg.llm.base_url == "http://localhost:11434/v1"  # rest of the section kept
    assert cfg.languages == ["fr", "en"]


def test_dotenv_overrides_file_and_env_overrides_dotenv(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(
        isolated,
        "JARVIS__LLM__MODEL=from-dotenv\n"
        "JARVIS__ASSISTANT_NAME=Alfred\n"
        "TELEGRAM_BOT_TOKEN=unrelated-and-ignored\n",
        name=".env",
    )
    monkeypatch.setenv("JARVIS__ASSISTANT_NAME", "Friday")
    cfg = load_config(_write(isolated, MINIMAL))

    assert cfg.llm.model == "from-dotenv"
    assert cfg.assistant_name == "Friday"


def test_dotenv_can_select_the_file(isolated: Path) -> None:
    config = _write(isolated, "llm: {model: via-dotenv}\n", name="other.yaml")
    _write(isolated, f"JARVIS_CONFIG={config.as_posix()}\n", name=".env")

    assert load_config().llm.model == "via-dotenv"


# --- Clear failures ---------------------------------------------------------------------


def test_unknown_hardware_names_file_field_value_and_choices(isolated: Path) -> None:
    message = _error(isolated, "hardware: quantum\n" + MINIMAL)

    assert "jarvis.yaml" in message
    assert "hardware" in message
    assert "quantum" in message
    assert "nvidia-cuda" in message and "cpu" in message


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        ("llm: {modle: x, model: y}\n", "llm.modle"),  # typo in a section
        ("halucinate: true\n" + MINIMAL, "halucinate"),  # unknown top-level key
        ("tts: {voise: ff_siwis}\n" + MINIMAL, "tts.voise"),
    ],
)
def test_unknown_keys_are_rejected(isolated: Path, yaml_text: str, expected: str) -> None:
    message = _error(isolated, yaml_text)
    assert expected in message
    assert "unknown key" in message


def test_unquoted_quiet_hours_suggest_quotes(isolated: Path) -> None:
    # YAML reads 21:30 without quotes as the number 1290.
    message = _error(isolated, MINIMAL + "quiet_hours: [21:30, 07:00]\n")
    assert "quiet_hours" in message
    assert "quotes" in message


def test_quiet_hours_set_twice_are_rejected(isolated: Path) -> None:
    # A top-level key before M2-07, now under household: never both, one silently lost.
    both = "quiet_hours: ['22:00', '07:00']\nhousehold: {quiet_hours: ['21:30', '07:00']}\n"
    message = _error(isolated, MINIMAL + both)
    assert "quiet_hours is set twice" in message


def test_the_old_quiet_hours_variable_is_not_ignored(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JARVIS__QUIET_HOURS", '["22:00", "07:00"]')
    message = _error(isolated, MINIMAL)
    assert "JARVIS__HOUSEHOLD__QUIET_HOURS" in message


def test_a_reminder_repeat_beyond_an_hour_is_rejected(isolated: Path) -> None:
    # A plugin event is answerable for an hour at most: beyond, no reminder would be said.
    message = _error(isolated, MINIMAL + "timers: {reminder_repeat_s: 4000}\n")
    assert "reminder_repeat_s" in message


@pytest.mark.parametrize("value", ["'25:99'", "'9h30'", "'21:30:00'"])
def test_invalid_quiet_hours_are_rejected(isolated: Path, value: str) -> None:
    message = _error(isolated, MINIMAL + f"quiet_hours: [{value}, '07:00']\n")
    assert "quiet_hours" in message


@pytest.mark.parametrize("languages", ["[French]", "[FR]", "[fr-BE]", "[]", "[fr, fr]"])
def test_invalid_languages_are_rejected(isolated: Path, languages: str) -> None:
    assert "languages" in _error(isolated, MINIMAL + f"languages: {languages}\n")


def test_base_url_needs_a_scheme(isolated: Path) -> None:
    message = _error(isolated, "llm: {model: x, base_url: 'localhost:11434'}\n")
    assert "llm.base_url" in message
    assert "http://" in message


def test_missing_model_is_reported(isolated: Path) -> None:
    assert "llm" in _error(isolated, "hardware: cpu\n")


def test_invalid_yaml_is_reported(isolated: Path) -> None:
    message = _error(isolated, "llm: {model: x\n")
    assert "jarvis.yaml" in message
    assert "YAML" in message


def test_yaml_must_be_a_mapping(isolated: Path) -> None:
    assert "mapping" in _error(isolated, "- hardware\n- cpu\n")


def test_missing_file_suggests_jarvis_config(isolated: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config()  # default config/dev-laptop.yaml does not exist in the empty folder
    message = str(excinfo.value)

    assert "dev-laptop.yaml" in message
    assert "JARVIS_CONFIG" in message


def test_one_line_per_problem(isolated: Path) -> None:
    message = _error(isolated, "hardware: quantum\nlanguages: [French]\nllm: {model: x}\n")
    assert len([line for line in message.splitlines() if line.startswith("  - ")]) == 2


# --- LLM (ticket P-03) --------------------------------------------------------------------


def test_llm_defaults(isolated: Path) -> None:
    llm = load_config(_write(isolated, MINIMAL)).llm

    assert llm.backend == "openai-compatible"
    assert llm.base_url == "http://localhost:11434/v1"  # Ollama
    assert llm.request_timeout_s == 120.0
    # The home server keeps the model loaded: reloading it costs 25 s (M1-04).
    assert llm.keep_alive == -1


def test_dev_laptop_uses_gemma_4_on_ollama() -> None:
    # ADR 0014: chosen on the tool-calling suite, at Google's recommended sampling.
    llm = load_config(DEV_LAPTOP).llm
    assert (llm.backend, llm.model) == ("openai-compatible", "gemma4:26b")
    assert (llm.temperature, llm.top_p, llm.reasoning) == (1.0, 0.95, "off")
    assert llm.keep_alive == "30m"  # frees the GPU when Ben is not working on Jarvis
    assert llm.context_tokens == 32768  # what Ollama loads there; `jarvis check` compares


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("-1", -1),
        ("0", 0),
        ("1800", 1800),
        ("30m", "30m"),
        ("1h30m", "1h30m"),
        ("-1m", "-1m"),
        ("90s", "90s"),
        ("null", None),
        # Ollama refuses a duration without its unit: a number in text is sent as a number.
        ("'-1'", -1),
    ],
)
def test_keep_alive_is_seconds_or_a_duration(isolated: Path, value: str, expected: object) -> None:
    llm = load_config(_write(isolated, f"llm: {{model: x, keep_alive: {value}}}\n")).llm
    assert llm.keep_alive == expected


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        ("llm: {model: x, backend: anthropic}\n", "llm.backend"),
        ("llm: {model: x, request_timeout_s: 0}\n", "llm.request_timeout_s"),
        ("llm: {model: x, keep_alive: true}\n", "llm.keep_alive"),
        ("llm: {model: x, keep_alive: 30 minutes}\n", "llm.keep_alive"),
        ("llm: {model: x, keep_alive: ''}\n", "llm.keep_alive"),
    ],
)
def test_invalid_llm_settings_are_rejected(isolated: Path, yaml_text: str, expected: str) -> None:
    assert expected in _error(isolated, yaml_text)


# --- Audio (ticket P-01) ------------------------------------------------------------------


def test_dev_laptop_uses_wasapi_and_right_ctrl() -> None:
    audio = load_config(DEV_LAPTOP).audio

    assert audio.host_api == "wasapi"
    assert audio.push_to_talk_key == "ctrl_r"
    assert audio.mode == "voice"  # a tap opens listening, the voice ends it (M1-06)


def test_audio_defaults(isolated: Path) -> None:
    audio = load_config(_write(isolated, MINIMAL)).audio

    assert audio.host_api is None  # system default: MME on Windows, ALSA on a Raspberry Pi
    assert audio.input_device is None and audio.output_device is None
    assert audio.push_to_talk_key == "ctrl_r"
    assert (audio.min_utterance_s, audio.max_utterance_s) == (0.3, 30.0)
    assert 0 < audio.pre_roll_s <= 0.5
    # End of speech from the voice (M1-06): off by default, 500 ms of silence when on.
    assert audio.mode == "push_to_talk"
    assert audio.vad == "silero"
    assert audio.end_silence_s == 0.5
    assert audio.vad_threshold == 0.5
    assert audio.listen_timeout_s == 5.0
    assert audio.follow_up_s == 8.0  # after an answer, in voice mode (M1-09)
    assert (audio.barge_in_s, audio.barge_in_margin) == (0.3, 2.0)  # speech over Jarvis (M1-08)


def test_devices_by_index_or_name(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS__AUDIO__INPUT_DEVICE", "24")  # environment values are strings
    audio = load_config(_write(isolated, MINIMAL + "audio: {output_device: Realtek}\n")).audio

    assert audio.input_device == 24
    assert audio.output_device == "Realtek"


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        ("audio: {push_to_talk_key: Right Ctrl}\n", "audio.push_to_talk_key"),
        ("audio: {min_utterance_s: 5, max_utterance_s: 2}\n", "max_utterance_s"),
        ("audio: {max_utterance_s: 0}\n", "audio.max_utterance_s"),
        ("audio: {input_device: ''}\n", "audio.input_device"),
        ("audio: {micro: 1}\n", "audio.micro"),
        ("audio: {mode: always}\n", "audio.mode"),
        ("audio: {end_silence_s: 0}\n", "audio.end_silence_s"),
        ("audio: {vad_threshold: 1.5}\n", "audio.vad_threshold"),
        ("audio: {listen_timeout_s: 0}\n", "audio.listen_timeout_s"),
        ("audio: {vad: webrtc}\n", "audio.vad"),
        ("audio: {mode: voice, listen_timeout_s: 40}\n", "listen_timeout_s"),
        ("audio: {mode: voice, follow_up_s: 30}\n", "follow_up_s"),
        ("audio: {follow_up_s: -1}\n", "audio.follow_up_s"),
        ("audio: {follow_up_s: 0.5}\n", "follow_up_s"),
        ("audio: {barge_in_s: -0.1}\n", "audio.barge_in_s"),
        ("audio: {barge_in_margin: 1.0}\n", "audio.barge_in_margin"),
    ],
)
def test_invalid_audio_settings_are_rejected(isolated: Path, yaml_text: str, expected: str) -> None:
    assert expected in _error(isolated, MINIMAL + yaml_text)


# --- Speech-to-text (ticket P-02) ---------------------------------------------------------


def test_stt_defaults(isolated: Path) -> None:
    stt = load_config(_write(isolated, MINIMAL)).stt

    assert (stt.backend, stt.model) == ("faster-whisper", "large-v3-turbo")
    assert (stt.compute_type, stt.cpu_compute_type) == ("int8_float16", "int8")
    assert stt.beam_size == 1  # measured on the RTX 5090: beam 5 costs ~40 ms for no gain
    assert stt.vad_filter is True
    assert stt.model_dir is None  # Hugging Face cache
    assert stt.incremental is True  # ADR 0009
    assert (stt.pass_interval_s, stt.commit_pause_s) == (1.0, 0.3)


def test_dev_laptop_transcribes_on_the_gpu() -> None:
    config = load_config(DEV_LAPTOP)
    assert config.hardware == "nvidia-cuda"
    assert config.stt.backend == "faster-whisper"


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        ("stt: {beam_size: 0}\n", "stt.beam_size"),
        ("stt: {compute_type: ''}\n", "stt.compute_type"),
        ("stt: {vad: true}\n", "stt.vad"),
        ("stt: {pass_interval_s: 0.1}\n", "stt.pass_interval_s"),
        ("stt: {commit_pause_s: 0}\n", "stt.commit_pause_s"),
    ],
)
def test_invalid_stt_settings_are_rejected(isolated: Path, yaml_text: str, expected: str) -> None:
    assert expected in _error(isolated, MINIMAL + yaml_text)


# --- Household and timers (ticket P-05) ---------------------------------------------------


def test_household_and_timer_defaults(isolated: Path) -> None:
    config = load_config(_write(isolated, MINIMAL))

    assert config.household.timezone == "Europe/Brussels"
    # No coordinates in the repository: the operator sets them in .env (personal data).
    assert (config.household.latitude, config.household.longitude) == (None, None)
    assert (config.timers.ring_interval_s, config.timers.ring_timeout_s) == (10.0, 300.0)
    assert config.tools.searxng_url == "http://localhost:8888"
    # M2-01: tools chosen by a small multilingual model on the CPU, 8 per turn.
    assert (config.tools.embedder, config.tools.max_per_turn) == ("onnx", 20)
    assert config.tools.embedder_model == "intfloat/multilingual-e5-small"
    assert config.memory.db_path == "data/memory.sqlite3"  # data/ is never committed
    assert config.personality.core_path == "personality/core.md"
    assert (config.turn_log.path, config.turn_log.retention_days) == ("data/turns.jsonl", 30)
    assert config.trial_log.path == "data/trial-log.md"  # data/ is never committed


def test_household_location_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS__HOUSEHOLD__LATITUDE", "50.85")
    monkeypatch.setenv("JARVIS__HOUSEHOLD__LONGITUDE", "4.35")
    household = load_config(DEV_LAPTOP).household
    assert (household.latitude, household.longitude) == (50.85, 4.35)


def test_dev_laptop_has_no_coordinates() -> None:
    text = DEV_LAPTOP.read_text(encoding="utf-8")
    assert "latitude" not in text and "longitude" not in text


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        ("household: {timezone: Mars/Olympus}\n", "household.timezone"),
        ("household: {latitude: 91}\n", "household.latitude"),
        ("household: {longitude: -181}\n", "household.longitude"),
        ("household: {latitude: 50.8}\n", "both"),  # one coordinate without the other
        ("timers: {ring_interval_s: 0}\n", "timers.ring_interval_s"),
        ("timers: {ring_interval_s: 20, ring_timeout_s: 10}\n", "ring_timeout_s"),
        ("tools: {searxng_url: localhost:8888}\n", "tools.searxng_url"),
        ("memory: {db_path: ''}\n", "memory.db_path"),
        ("personality: {core_path: ''}\n", "personality.core_path"),
        ("turn_log: {retention_days: 0}\n", "turn_log.retention_days"),
        ("trial_log: {path: ''}\n", "trial_log.path"),
    ],
)
def test_invalid_household_and_timer_settings_are_rejected(
    isolated: Path, yaml_text: str, expected: str
) -> None:
    assert expected in _error(isolated, MINIMAL + yaml_text)


def test_push_to_talk_ignores_the_listen_timeout(isolated: Path) -> None:
    audio = load_config(_write(isolated, MINIMAL + "audio: {max_utterance_s: 4}\n")).audio
    assert audio.max_utterance_s == 4  # listen_timeout_s (5 s) only matters in voice mode


def test_the_wake_word_is_off_unless_asked(isolated: Path) -> None:
    config = load_config(_write(isolated, MINIMAL))
    assert not config.wake_word.enabled
    assert config.wake_word.threshold is None  # the model's own
    assert config.wake_word.pre_roll_s == 1.2
    assert config.wake_word.reply_after_s == 1.0  # the name alone: "Oui ?"


def test_the_wake_word_needs_voice_mode(isolated: Path) -> None:
    text = MINIMAL + "audio: {mode: push_to_talk}\nwake_word: {enabled: true}\n"
    assert "audio.mode: voice" in _error(isolated, text)


def test_the_wake_word_threshold_is_a_probability(isolated: Path) -> None:
    text = MINIMAL + "audio: {mode: voice}\nwake_word: {enabled: true, threshold: 1.0}\n"
    assert "threshold" in _error(isolated, text)


def test_the_reply_to_the_name_alone_needs_a_delay(isolated: Path) -> None:
    text = MINIMAL + "audio: {mode: voice}\nwake_word: {enabled: true, reply_after_s: 0}\n"
    assert "reply_after_s" in _error(isolated, text)


def test_the_wake_word_can_be_turned_on(isolated: Path) -> None:
    text = MINIMAL + "audio: {mode: voice}\nwake_word: {enabled: true, threshold: 0.99}\n"
    config = load_config(_write(isolated, text))
    assert config.wake_word.enabled and config.wake_word.threshold == 0.99


def test_the_telegram_token_comes_from_the_environment_and_is_never_shown(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M3-08, ADR 0021: one private bot per household, its token in `.env`.
    assert load_config(_write(isolated, MINIMAL)).telegram.token is None
    monkeypatch.setenv("JARVIS__TELEGRAM__TOKEN", "42:SECRET")
    cfg = load_config(_write(isolated, MINIMAL))
    assert cfg.telegram.token is not None
    assert cfg.telegram.token.get_secret_value() == "42:SECRET"
    assert "SECRET" not in repr(cfg) and cfg.telegram.poll_timeout_s == 30


def test_an_empty_telegram_token_is_no_token(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JARVIS__TELEGRAM__TOKEN", "")
    assert load_config(_write(isolated, MINIMAL)).telegram.token is None


def test_a_telegram_token_pasted_with_spaces_is_trimmed(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JARVIS__TELEGRAM__TOKEN", "  42:SECRET \n")
    token = load_config(_write(isolated, MINIMAL)).telegram.token
    assert token is not None and token.get_secret_value() == "42:SECRET"
