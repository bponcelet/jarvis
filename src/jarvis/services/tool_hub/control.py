"""Jarvis's own control tools, built into the registry (M3-07, ADR 0018 amended).

"Stop everything" acts on the household's pause, on `policy`'s grants and on the calls
running: no plugin may (a plugin never reads Jarvis's database, nor calls Jarvis). So
it is declared here, as a manifest only the registry holds (`transport: builtin`), and
goes the way of any call: `policy` decides it (hidden, so on the table alone: the
`control` row allows every role, whatever the cells), the action log records it, and
`policy` decides it again at execution.

"Reprends" lifts that pause (PR 4): the `resume` row is a parent's, whatever the cells,
and unlike the halt it never runs without its line in the action log.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from jarvis.services.tool_hub.manifest import PluginManifest

HALT = "control.halt"
RESUME = "control.resume"

# How long "stop everything" waits for the household's write lock before saying that
# the pause holds until the restart only: never pysqlite's 5 s on the voice path.
PAUSE_WAIT_MS = 500

CONTROL = PluginManifest.model_validate(
    {
        "id": "control",
        "version": "1.0.0",
        "scope": "household",
        "transport": "builtin",
        "capability": {"fr": "tout arrêter", "en": "stop everything"},
        "tools": [
            {
                "name": HALT,
                "description": "Stop everything: speech, rings, waiting and running "
                "actions; pause Jarvis's own initiatives.",
                "category": "control",
                "side_effect": "reversible",
                "hidden": True,
                "parameters": {
                    "type": "object",
                    "properties": {"what": {"type": "string", "enum": ["everything"]}},
                    "required": ["what"],
                },
            },
            {
                "name": RESUME,
                "description": "Lift the pause: Jarvis may take initiatives again.",
                "category": "resume",
                "side_effect": "reversible",
                "hidden": True,
                "parameters": {
                    "type": "object",
                    "properties": {"what": {"type": "string", "enum": ["initiatives"]}},
                    "required": ["what"],
                },
            },
        ],
    }
)


class PauseKeeper(Protocol):
    """The household's pause (`Household`): held in this process at once, then written."""

    def hold_pause(self, now: datetime) -> None: ...

    def pause(self, *, now: datetime | None = None, wait_ms: int | None = None) -> str: ...

    def resume(self, *, logged: bool, wait_ms: int | None = None) -> str | None: ...
