"""Command-line entry point: `uv run jarvis [run|check|devices]`."""

from __future__ import annotations

import argparse
import sys

from jarvis.shared import i18n
from jarvis.shared.config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis", description="Local-first family voice assistant"
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", "check", "devices"],
        help="run the prototype loop (default), check prerequisites, or list audio devices",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    i18n.configure(languages=config.languages)
    # Implemented by tickets P-01 (devices), P-09 (check) and the prototype loop (P-01 to P-08).
    print(f"'jarvis {args.command}' is not implemented yet: see docs/tickets/prototype.md")
    return 1


if __name__ == "__main__":
    sys.exit(main())
