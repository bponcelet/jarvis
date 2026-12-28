"""Command-line entry point (`uv run jarvis`)."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from jarvis import check
from jarvis.__main__ import main
from jarvis.satellite import devices
from jarvis.services.household.commands import held_elsewhere
from jarvis.shared.config import JarvisConfig
from jarvis.shared.i18n import t

from .satellite.fakes import device_table

DEV_LAPTOP = Path(__file__).resolve().parents[1] / "config" / "dev-laptop.yaml"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in list(os.environ):
        if name.upper().startswith("JARVIS"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def checked(monkeypatch: pytest.MonkeyPatch) -> list[JarvisConfig]:
    """`jarvis check` without its checks: they contact the model, the GPU and the network."""
    seen: list[JarvisConfig] = []

    async def run_checks(config: JarvisConfig) -> int:
        seen.append(config)
        return 1

    monkeypatch.setattr(check, "run_checks", run_checks)
    return seen


def test_check_runs_the_checks_and_returns_their_code(
    monkeypatch: pytest.MonkeyPatch, checked: list[JarvisConfig]
) -> None:
    monkeypatch.setenv("JARVIS_CONFIG", str(DEV_LAPTOP))
    assert main(["check"]) == 1
    assert [config.llm.model for config in checked] == ["gemma4:26b"]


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
    isolated: Path, monkeypatch: pytest.MonkeyPatch, checked: list[JarvisConfig]
) -> None:
    config = isolated / "en-first.yaml"
    config.write_text("languages: [en, fr]\nllm: {model: x}\n", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG", str(config))

    main(["check"])
    assert t("memory.not_found", "nl") == "I can't find that in what I know."


@pytest.mark.parametrize("command", [[], ["run"], ["talk"]])  # P-09: `jarvis` talks
def test_talk_without_the_personality_core_stops_with_its_path(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys, command: list[str]
) -> None:
    # P-07: the core is read from the folder Jarvis runs from; here, an empty folder.
    monkeypatch.setenv("JARVIS_CONFIG", str(DEV_LAPTOP))
    assert main(command) == 2
    assert "personality core not found: personality/core.md" in capsys.readouterr().err
    assert not (isolated / "data").exists()  # stopped before opening the memory


def test_missing_config_stops_startup(capsys) -> None:  # type: ignore[no-untyped-def]
    assert main(["check"]) == 2
    assert "JARVIS_CONFIG" in capsys.readouterr().err


# --- jarvis devices (ticket P-01) -------------------------------------------------------------


def test_devices_lists_inputs_and_outputs(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("JARVIS_CONFIG", str(DEV_LAPTOP))  # host_api: wasapi
    monkeypatch.setattr(devices, "query", device_table)

    assert main(["devices"]) == 0
    out = capsys.readouterr().out
    assert "Input devices" in out and "Output devices" in out
    assert "Microphone Array (Realtek(R) Audio)" in out and "Speakers (Realtek(R) Audio)" in out


def test_devices_all_lists_every_host_api(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("JARVIS_CONFIG", str(DEV_LAPTOP))
    monkeypatch.setattr(devices, "query", device_table)

    assert main(["devices", "--all"]) == 0
    assert "Microphone Array (Realtek(R) Au" in capsys.readouterr().out  # an MME device


def test_devices_still_lists_when_the_configured_device_is_wrong(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    config = isolated / "jarvis.yaml"
    config.write_text(
        "llm: {model: x}\naudio: {host_api: wasapi, input_device: jabra}\n", encoding="utf-8"
    )
    monkeypatch.setenv("JARVIS_CONFIG", str(config))
    monkeypatch.setattr(devices, "query", device_table)

    assert main(["devices"]) == 2
    captured = capsys.readouterr()
    assert "Microphone Array (Realtek(R) Audio)" in captured.out  # to pick the right one
    assert "audio.input_device" in captured.err and "jabra" in captured.err


def test_devices_without_the_voice_extra_gives_an_install_hint(  # type: ignore[no-untyped-def]
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setenv("JARVIS_CONFIG", str(DEV_LAPTOP))
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # import fails as if not installed

    assert main(["devices"]) == 1
    err = capsys.readouterr().err
    assert "uv sync --extra voice" in err and "Traceback" not in err


# --- listen (ticket P-02) --------------------------------------------------------------------


def test_listen_without_the_voice_extra_gives_an_install_hint(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    config = isolated / "jarvis.yaml"
    config.write_text("hardware: cpu\nllm: {model: m}\n", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG", str(config))
    monkeypatch.setattr(devices, "query", device_table)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # import fails as if not installed

    assert main(["listen"]) == 1
    err = capsys.readouterr().err
    assert "uv sync --extra voice" in err and "Traceback" not in err


def test_listen_with_an_unknown_backend_explains(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    config = isolated / "jarvis.yaml"
    config.write_text("llm: {model: m}\nstt: {backend: whisper.cpp}\n", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG", str(config))
    monkeypatch.setattr(devices, "query", device_table)

    assert main(["listen"]) == 2
    assert "whisper.cpp" in capsys.readouterr().err


# --- ask (ticket P-03) ------------------------------------------------------------------


def _llm_config(isolated: Path, monkeypatch: pytest.MonkeyPatch, backend: str = "fake") -> None:
    config = isolated / "llm.yaml"
    config.write_text(f"llm: {{model: test-model, backend: {backend}}}\n", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG", str(config))


def test_ask_streams_the_answer(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _llm_config(isolated, monkeypatch)

    assert main(["ask", "Quelle", "heure", "est-il", "?"]) == 0
    out = capsys.readouterr().out
    assert "test-model" in out
    assert "D'accord." in out  # FakeLLM's reply


def test_ask_needs_a_question(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _llm_config(isolated, monkeypatch)
    assert main(["ask"]) == 2
    assert "needs a question" in capsys.readouterr().err


def test_ask_reports_an_unavailable_server(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from jarvis.backends import factory
    from jarvis.backends.fake import FakeLLM

    _llm_config(isolated, monkeypatch, backend="openai-compatible")
    monkeypatch.setattr(factory, "make_llm", lambda config: FakeLLM(available=False))

    assert main(["ask", "Bonjour"]) == 2
    err = capsys.readouterr().err
    assert "unavailable" in err and "Traceback" not in err


# --- eval (ticket M1-01) ---------------------------------------------------------------


CORE = Path(__file__).resolve().parents[1] / "personality" / "core.md"
TIMER_CASE = (
    '{"category": "timers", "input": "Pense à un minuteur de dix minutes", '
    '"expect": {"tool": "timer.start", "arguments": {"minutes": 10}}}\n'
    '{"category": "chat", "input": "Bonjour", "expect": {"tool": null}}\n'
)


def _eval_config(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config = isolated / "eval.yaml"
    config.write_text(
        "llm: {model: test-model, backend: fake}\n"
        f"personality: {{core_path: '{CORE.as_posix()}'}}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("JARVIS_CONFIG", str(config))
    cases = isolated / "cases.jsonl"
    cases.write_text(TIMER_CASE, encoding="utf-8")
    return cases


def test_eval_tools_scores_the_cases_and_saves_the_results(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cases = _eval_config(isolated, monkeypatch)

    assert main(["eval", "tools", "--cases", str(cases), "--model", "other-model"]) == 0
    out = capsys.readouterr().out
    # The fake model answers "D'accord." without tools: the chat case passes, the timer fails.
    assert "other-model at 0.15: 50% (1/2)" in out
    assert "- [timers] 'Pense à un minuteur de dix minutes': expected timer.start" in out
    (saved,) = (isolated / "evals" / "results").glob("*-other-model.json")
    assert (isolated / "evals" / "results" / "summary.md").exists()

    assert main(["eval", "compare", str(saved), str(saved)]) == 0
    assert "score 50% -> 50%" in capsys.readouterr().out


def test_eval_only_runs_one_category(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cases = _eval_config(isolated, monkeypatch)
    assert main(["eval", "tools", "--cases", str(cases), "--only", "chat"]) == 0
    assert "100% (1/1)" in capsys.readouterr().out


def test_eval_latency_measures_the_requests_and_saves_the_results(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _eval_config(isolated, monkeypatch)
    config = isolated / "eval.yaml"  # fake ears and voice too: no model to load
    config.write_text(
        config.read_text(encoding="utf-8") + "stt: {backend: fake}\ntts: {backend: fake}\n",
        encoding="utf-8",
    )
    requests = isolated / "fr.jsonl"
    lines = [
        '{"kind": "warm_up", "input": "Bonjour."}',
        '{"kind": "question", "input": "Quelle est la capitale de la Belgique ?"}',
        '{"kind": "tool", "input": "Quelle heure est-il ?"}',
    ]
    requests.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr("jarvis.evals.latency.PAUSE_S", 0.0)

    # --only keeps the warm-up and the requests of that kind.
    assert main(["eval", "latency", "--cases", str(requests), "--only", "tool"]) == 0
    out = capsys.readouterr().out
    assert "2 requests on test-model" in out and "Power scheme:" in out
    (saved,) = (isolated / "evals" / "results").glob("latency-*-test-model.json")
    assert [m["input"] for m in json.loads(saved.read_text("utf-8"))["measures"]] == [
        "Quelle heure est-il ?"
    ]
    assert (isolated / "evals" / "results" / "latency.md").exists()


def test_eval_latency_keeps_no_run_the_model_did_not_answer(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _eval_config(isolated, monkeypatch)
    config = isolated / "eval.yaml"
    config.write_text(
        config.read_text(encoding="utf-8") + "stt: {backend: fake}\ntts: {backend: fake}\n",
        encoding="utf-8",
    )
    requests = isolated / "fr.jsonl"
    lines = [
        '{"kind": "warm_up", "input": "Bonjour."}',
        '{"kind": "question", "input": "Quelle est la capitale de la Belgique ?"}',
    ]
    requests.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr("jarvis.evals.latency.PAUSE_S", 0.0)
    # The CLI's part only: the counting is tested in tests/evals/test_latency.py.
    monkeypatch.setattr("jarvis.evals.latency.unanswered", lambda measure: True)
    monkeypatch.setattr("jarvis.evals.latency.answer_warnings", lambda measures: ["silent"])

    assert main(["eval", "latency", "--cases", str(requests)]) == 1
    captured = capsys.readouterr()
    assert "results not saved" in captured.err
    assert not list((isolated / "evals" / "results").glob("latency-*.json"))


@pytest.mark.parametrize("count", ["0", "5"])
def test_eval_latency_takes_one_to_four_speakers(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys, count: str
) -> None:
    _eval_config(isolated, monkeypatch)
    requests = isolated / "fr.jsonl"
    requests.write_text('{"kind": "warm_up", "input": "Bonjour."}\n', encoding="utf-8")
    assert main(["eval", "latency", "--cases", str(requests), "--speakers", count]) == 2
    assert "1 to 4" in capsys.readouterr().err


def test_eval_latency_with_speakers_identifies_each_turn(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import numpy as np

    from jarvis.backends.fake import FakeSpeakerEncoder, FakeVoiceActivityDetector
    from jarvis.evals import latency
    from jarvis.shared.engines import CAPTURE_SAMPLE_RATE

    _eval_config(isolated, monkeypatch)
    config = isolated / "eval.yaml"
    config.write_text(
        config.read_text(encoding="utf-8") + "stt: {backend: fake}\ntts: {backend: fake}\n",
        encoding="utf-8",
    )
    requests = isolated / "fr.jsonl"
    lines = [
        '{"kind": "warm_up", "input": "Bonjour."}',
        '{"kind": "question", "input": "Quelle est la capitale de la Belgique ?"}',
    ]
    requests.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr("jarvis.evals.latency.PAUSE_S", 0.0)
    asked: list[int] = []

    def tone(voice: str, text: str) -> Any:
        time = np.arange(2 * CAPTURE_SAMPLE_RATE) / CAPTURE_SAMPLE_RATE
        pitch = {"a": 200, "b": 325}[voice]
        return (0.3 * np.sin(2 * np.pi * pitch * time)).astype(np.float32)

    def speakers(config: Any, count: int) -> latency.Speakers:  # no Kokoro in unit tests
        asked.append(count)
        return latency.Speakers(("a", "b"), tone, FakeSpeakerEncoder(), FakeVoiceActivityDetector())

    monkeypatch.setattr("jarvis.__main__._latency_speakers", speakers)
    assert main(["eval", "latency", "--cases", str(requests), "--speakers", "2"]) == 0
    assert asked == [2]
    assert "identified: 1 of 1" in capsys.readouterr().out
    summary = (isolated / "evals" / "results" / "latency.md").read_text("utf-8")
    assert summary.splitlines()[-1].endswith(", 2 speakers |")


def test_eval_latency_says_which_voice_could_not_be_enrolled(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import numpy as np

    from jarvis.backends.fake import FakeSpeakerEncoder, FakeVoiceActivityDetector
    from jarvis.evals import latency

    _eval_config(isolated, monkeypatch)
    config = isolated / "eval.yaml"  # no faster-whisper or Kokoro in CI
    config.write_text(
        config.read_text(encoding="utf-8") + "stt: {backend: fake}\ntts: {backend: fake}\n",
        encoding="utf-8",
    )
    requests = isolated / "fr.jsonl"
    requests.write_text('{"kind": "warm_up", "input": "Bonjour."}\n', encoding="utf-8")

    def silent(config: Any, count: int) -> latency.Speakers:
        def render(voice: str, text: str) -> Any:
            return np.zeros(100, np.float32)

        return latency.Speakers(("a",), render, FakeSpeakerEncoder(), FakeVoiceActivityDetector())

    monkeypatch.setattr("jarvis.__main__._latency_speakers", silent)
    assert main(["eval", "latency", "--cases", str(requests), "--speakers", "1"]) == 1
    assert "jarvis: the voice 'a' could not be enrolled" in capsys.readouterr().err


def test_eval_latency_names_a_bad_request(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _eval_config(isolated, monkeypatch)
    requests = isolated / "fr.jsonl"
    requests.write_text('{"kind": "chat", "input": "x"}\n', encoding="utf-8")
    assert main(["eval", "latency", "--cases", str(requests)]) == 2
    assert "fr.jsonl:1" in capsys.readouterr().err


def test_eval_needs_a_known_suite(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _eval_config(isolated, monkeypatch)
    assert main(["eval", "voice"]) == 2
    assert "eval tools" in capsys.readouterr().err


def test_eval_names_a_bad_case(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cases = _eval_config(isolated, monkeypatch)
    cases.write_text('{"input": "x"}\n', encoding="utf-8")
    assert main(["eval", "tools", "--cases", str(cases)]) == 2
    assert "cases.jsonl:1" in capsys.readouterr().err


# --- eval wake --live (M1-07) -------------------------------------------------------


def test_eval_wake_live_takes_no_name(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _eval_config(isolated, monkeypatch)
    assert main(["eval", "wake", "--live", "Camille"]) == 2
    assert "takes no name" in capsys.readouterr().err


def test_eval_wake_live_starts_the_session_with_each_phrase_twice(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _eval_config(isolated, monkeypatch)
    seen: dict[str, object] = {}

    async def session(config: object, **kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr("jarvis.satellite.wake_live.wake_command", session)
    monkeypatch.setattr(devices, "query", device_table)
    assert main(["eval", "wake", "--live", "--minutes", "1"]) == 0
    assert seen["turns"] is None and seen["minutes"] == 1


def test_log_shows_the_action_log(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _llm_config(isolated, monkeypatch)
    assert main(["log", "--today"]) == 0
    assert capsys.readouterr().out == "No action logged.\n"
    assert main(["log", "everything"]) == 2
    assert "log [--today] [--name <name>]" in capsys.readouterr().err


def test_resume_is_a_command(  # type: ignore[no-untyped-def]
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _llm_config(isolated, monkeypatch)
    assert main(["resume"]) == 0
    assert capsys.readouterr().out == held_elsewhere("fr") + "\n"
    assert main(["resume", "now"]) == 2
    assert "use `resume`" in capsys.readouterr().err
