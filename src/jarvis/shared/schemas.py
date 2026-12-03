"""Export the event JSON Schemas to docs/schemas/ (ticket M0-03).

Usage: `uv run python -m jarvis.shared.schemas`. A test fails when the committed
files differ from the models, so contract changes always show up in the PR diff.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import get_args

from jarvis.shared.events import AnyEvent, Event

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "docs" / "schemas"


def event_classes() -> list[type[Event]]:
    """Every event in `AnyEvent`, in declaration order."""
    union = get_args(AnyEvent)[0]
    return list(get_args(union))


def render_all() -> dict[str, str]:
    """Map `<type>.json` to the schema text, with sorted keys and LF line endings."""
    files: dict[str, str] = {}
    for event_class in event_classes():
        name = event_class.model_fields["type"].default
        # Wire format: what a producer emits and a consumer receives, every field present.
        schema = event_class.model_json_schema(mode="serialization")
        files[f"{name}.json"] = json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False)
        files[f"{name}.json"] += "\n"
    return files


def export(directory: Path = SCHEMA_DIR) -> list[Path]:
    """Write every schema to `directory` and remove schemas of deleted events."""
    directory.mkdir(parents=True, exist_ok=True)
    files = render_all()
    for stale in directory.glob("*.json"):
        if stale.name not in files:
            stale.unlink()
    written = []
    for name, text in files.items():
        path = directory / name
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        written.append(path)
    return written


def main() -> int:
    for path in export():
        print(path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
