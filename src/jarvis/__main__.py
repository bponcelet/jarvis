"""Command-line entry point: `uv run jarvis [run|check|devices|echo]`.

Messages printed here are for the operator (English), not for the family.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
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
        choices=["run", "check", "devices", "echo"],
        help="run the prototype loop (default), check prerequisites, list audio devices, "
        "or test the microphone, push-to-talk key and speaker (echo)",
    )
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


if __name__ == "__main__":
    sys.exit(main())
