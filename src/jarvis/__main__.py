"""Command-line entry point: `uv run jarvis [run|check|devices|echo|listen|ask|talk]`.

Messages printed here are for the operator (English), not for the family.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys

from jarvis.satellite import devices
from jarvis.shared import i18n
from jarvis.shared.config import ConfigError, JarvisConfig, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis", description="Local-first family voice assistant"
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", "check", "devices", "echo", "listen", "ask", "talk"],
        help="run the prototype loop (default), check prerequisites, list audio devices, "
        "test the microphone, push-to-talk key and speaker (echo), "
        "transcribe what you say and time it (listen), "
        "send a question to the LLM and time the answer (ask), "
        "or talk with Jarvis by voice and time each answer (talk)",
    )
    parser.add_argument("question", nargs="*", help="ask: the question to send to the LLM")
    parser.add_argument(
        "--all", action="store_true", help="devices: list every host API, not only audio.host_api"
    )
    args = parser.parse_args(argv)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    i18n.configure(languages=config.languages)

    if args.command == "devices":
        return _devices(config, show_all=args.all)
    if args.command == "echo":
        return _echo(config)
    if args.command == "listen":
        return _listen(config)
    if args.command == "ask":
        return _ask(config, " ".join(args.question).strip())
    if args.command == "talk":
        return _talk(config)
    # Implemented by tickets P-09 (check) and the prototype loop (P-01 to P-08).
    print(f"'jarvis {args.command}' is not implemented yet: see docs/tickets/prototype.md")
    return 1


def _devices(config: JarvisConfig, *, show_all: bool) -> int:
    audio = config.audio
    try:
        table = devices.query()
        devices.resolve_host_api(table, audio.host_api)
    except devices.AudioDeviceError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, devices.AudioSupportMissingError) else 2
    selected: dict[devices.Kind, devices.AudioDevice] = {}
    problems = []
    wanted_devices: tuple[tuple[devices.Kind, int | str | None], ...] = (
        ("input", audio.input_device),
        ("output", audio.output_device),
    )
    for kind, wanted in wanted_devices:
        try:
            selected[kind] = devices.select_device(table, wanted, kind, host_api=audio.host_api)
        except devices.AudioDeviceError as exc:
            problems.append(str(exc))
    print(
        devices.format_table(table, host_api=audio.host_api, selected=selected, show_all=show_all)
    )
    for problem in problems:
        print(f"jarvis: {problem}", file=sys.stderr)
    return 2 if problems else 0


def _echo(config: JarvisConfig) -> int:
    from jarvis.satellite.echo import run_echo
    from jarvis.satellite.keys import PynputKeyListener

    keys = PynputKeyListener(config.audio.push_to_talk_key)
    try:
        table = devices.query()
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(run_echo(config.audio, table, keys=keys))
    except (devices.AudioDeviceError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, devices.AudioSupportMissingError) else 2
    return 0


def _listen(config: JarvisConfig) -> int:
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import make_transcriber
    from jarvis.satellite.keys import PynputKeyListener
    from jarvis.satellite.listen import run_listen
    from jarvis.shared.engines import EngineUnavailableError

    # Shows the model load, the CPU fallback warning and the logged latency (P-02).
    # Jarvis at INFO; libraries (model download checks, per-call details) at WARNING.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("jarvis").setLevel(logging.INFO)
    try:
        table = devices.query()
        print(
            f"Loading speech-to-text ({config.stt.backend}, {config.stt.model}); "
            "the first run downloads the model.",
            flush=True,
        )
        transcriber = make_transcriber(config)
        keys = PynputKeyListener(config.audio.push_to_talk_key)
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(
                run_listen(
                    config.audio,
                    table,
                    keys=keys,
                    transcriber=transcriber,
                    languages=config.languages,
                )
            )
    except (EngineUnavailableError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        missing = (devices.AudioSupportMissingError, BackendMissingError)
        return 1 if isinstance(exc, missing) else 2
    return 0


def _ask(config: JarvisConfig, question: str) -> int:
    from jarvis.backends.factory import make_llm
    from jarvis.shared.engines import ChatMessage, EngineUnavailableError

    if not question:
        print(
            'jarvis: ask needs a question, e.g. jarvis ask "Quelle heure est-il ?"', file=sys.stderr
        )
        return 2
    # The log line gives the first-token time (P-03); libraries stay at WARNING.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("jarvis").setLevel(logging.INFO)
    llm = make_llm(config)

    async def stream() -> str | None:
        finish = None
        async for delta in llm.stream_chat([ChatMessage(role="user", content=question)]):
            if delta.text:
                print(delta.text, end="", flush=True)
            finish = delta.finish_reason or finish
        print(flush=True)
        return finish

    print(f"Asking {config.llm.model} at {config.llm.base_url}", flush=True)
    try:
        with contextlib.suppress(KeyboardInterrupt):
            if asyncio.run(stream()) == "length":
                print("(answer cut at the token limit)", flush=True)
    except EngineUnavailableError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    return 0


def _talk(config: JarvisConfig) -> int:
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import make_llm, make_synthesizer, make_transcriber
    from jarvis.satellite.keys import PynputKeyListener
    from jarvis.satellite.talk import run_talk
    from jarvis.services.memory.personality import load_core
    from jarvis.services.memory.store import FactStore
    from jarvis.services.orchestrator.trial_log import TrialLog
    from jarvis.services.orchestrator.turn_log import TurnLog
    from jarvis.services.scheduler.timers import Timers
    from jarvis.services.tool_hub.plugin import PluginServices
    from jarvis.services.tool_hub.registry import ToolRegistry
    from jarvis.shared.engines import EngineUnavailableError

    try:
        personality = load_core(config.personality.core_path)
    except ValueError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    print(f"Personality: {config.personality.core_path}", flush=True)
    memory = FactStore(config.memory.db_path)
    print(f"Memory: {len(memory.all())} facts in {config.memory.db_path}", flush=True)
    turn_log = TurnLog(
        config.turn_log.path,
        model=config.llm.model,
        voice=config.tts.voice,
        retention_days=config.turn_log.retention_days,
    )
    removed = turn_log.prune()
    print(
        f"Turn log: {len(turn_log)} turns in {config.turn_log.path} ({removed} removed, "
        f"older than {config.turn_log.retention_days} days); trial log: {config.trial_log.path}",
        flush=True,
    )

    def tools(timers: Timers) -> ToolRegistry:
        return ToolRegistry.load(PluginServices(config=config, timers=timers, memory=memory))

    # Jarvis at INFO (model loads, per-stage timings); libraries at WARNING.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("jarvis").setLevel(logging.INFO)
    try:
        table = devices.query()
        print(
            f"Loading speech-to-text ({config.stt.model}) and speech synthesis "
            f"({config.tts.backend}); the first run downloads the models.",
            flush=True,
        )
        transcriber = make_transcriber(config)
        synthesizer = make_synthesizer(config)
        llm = make_llm(config)
        keys = PynputKeyListener(config.audio.push_to_talk_key)
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(
                run_talk(
                    config.audio,
                    table,
                    keys=keys,
                    transcriber=transcriber,
                    llm=llm,
                    synthesizer=synthesizer,
                    languages=config.languages,
                    assistant_name=config.assistant_name,
                    tools=tools,
                    timer_settings=config.timers,
                    temperature=config.llm.temperature,
                    memory=memory,
                    personality=personality,
                    turn_log=turn_log,
                    trial_log=TrialLog(config.trial_log.path),
                )
            )
    except (EngineUnavailableError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        missing = (devices.AudioSupportMissingError, BackendMissingError)
        return 1 if isinstance(exc, missing) else 2
    finally:
        memory.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
