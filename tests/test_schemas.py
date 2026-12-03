"""The JSON Schemas in docs/schemas/ match the event models (ticket M0-03)."""

import json
from pathlib import Path

from jarvis.shared.schemas import SCHEMA_DIR, export, render_all

REGENERATE = "run `uv run python -m jarvis.shared.schemas` and commit docs/schemas/"


def test_one_schema_per_event() -> None:
    assert sorted(render_all()) == [
        "action_decision.json",
        "assistant_reply.json",
        "proactive_candidate.json",
        "tool_call.json",
        "tool_result.json",
        "utterance.json",
    ]


def test_committed_schemas_are_up_to_date() -> None:
    committed = {p.name: p.read_text(encoding="utf-8") for p in SCHEMA_DIR.glob("*.json")}
    assert committed == render_all(), REGENERATE


def test_schemas_are_valid_json_with_required_contract_fields() -> None:
    for name, text in render_all().items():
        schema = json.loads(text)
        # On the wire every event carries these, even if Python fills them by default.
        assert {"type", "id", "lang", "created_at"} <= set(schema["required"]), name
        assert schema["properties"]["lang"]["pattern"] == "^[a-z]{2}$", name
        assert "UTC" in schema["properties"]["created_at"]["description"], name


def test_export_writes_lf_files_and_removes_stale_ones(tmp_path: Path) -> None:
    (tmp_path / "removed_event.json").write_text("{}", encoding="utf-8")

    export(tmp_path)

    assert sorted(p.name for p in tmp_path.glob("*.json")) == sorted(render_all())
    assert b"\r\n" not in (tmp_path / "utterance.json").read_bytes()
