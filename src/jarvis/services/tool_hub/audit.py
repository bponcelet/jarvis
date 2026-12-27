"""What the registry writes to the action log, for each decision and each execution
(ticket M3-05). The log itself lives in the household database
(`household.action_log`); the registry knows it only through `ActionRecorder`.

A line keeps the call's arguments, each text cut at `MAX_TEXT` characters, except in the
`memory` category: there it keeps the fact's id only, never its text, so a fact forgotten
does not stay a year in the log. A decision to remember comes before the fact has an id:
its line has no arguments; the execution's carries the id the plugin returns.
"""

from __future__ import annotations

from typing import Any, Protocol

from jarvis.services.tool_hub.manifest import ToolManifest

MAX_TEXT = 200
# The categories whose arguments are personal text kept elsewhere, and erased there: only
# the ids of `ID_FIELDS` the tool's result carries are logged.
IDS_ONLY = frozenset({"memory"})
ID_FIELDS = ("fact_id",)


class ActionLogError(RuntimeError):
    """A line could not be written; the message holds no content of it."""


DECIDED = "decided"  # a decision line's status; an execution's is `running`, then its own
RUNNING = "running"
# Cancelled while it ran (a barge-in, "stop"), or found `running` at the next start.
INTERRUPTED = "interrupted"
# The reason of a decision denied because its line could not be written: not `policy`'s.
LOG_UNAVAILABLE = "action log unavailable"
# The reasons of the denied lines the registry writes itself (`ToolRegistry._attempted`):
# for a call `policy` never saw, or an approval answer from no parent. None is a decision
# of `policy`'s (M3-10's suite tells them).
HIDDEN_TOOL = "a hidden tool"
UNKNOWN_TOOL = "unknown tool"
NOT_AN_OBJECT = "the arguments are not a JSON object"
NO_PARENT = "an approval answer from no parent: ignored"
NOT_DECIDED_BY_POLICY = frozenset({HIDDEN_TOOL, UNKNOWN_TOOL, NOT_AN_OBJECT, NO_PARENT})
# The start of a denied line the registry writes itself when it refuses a yes, an
# approval or a held call (`ToolRegistry._refused`): told from a decision of `policy`'s.
REFUSED = "refused: "


class ActionRecorder(Protocol):
    """The action log, as the registry writes it (`household.action_log.ActionLog`)."""

    def decided(
        self,
        *,
        profile_id: str | None,
        tool: str,
        arguments: dict[str, Any],
        decision: str,
        reason: str,
    ) -> str:
        """A decision of `policy`: its line id, which an approval refers to (M3-08).
        `ActionLogError` if the line cannot be written."""

    def started(
        self,
        *,
        profile_id: str | None,
        tool: str,
        arguments: dict[str, Any],
        decision: str,
    ) -> str:
        """An execution about to run: its line id. `ActionLogError` if not written."""

    def finished(
        self, line_id: str, *, status: str, summary: str, arguments: dict[str, Any] | None
    ) -> None:
        """The execution's result. `ActionLogError` if it cannot be written."""

    def asked(self, action_log_id: str, *, requested_by: str | None) -> str:
        """A parent's approval asked for the call decided on that line (M3-08): its id.
        `ActionLogError` if it cannot be written."""

    def answered(self, approval_id: str, *, status: str, answered_by: str | None) -> bool:
        """How the approval ended: True if this answer decided. `ActionLogError` if it
        cannot be written."""


def logged_arguments(
    tool: ToolManifest, arguments: dict[str, Any], data: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The arguments as a log line keeps them; `data` is the result's, for the ids."""
    if tool.category in IDS_ONLY:
        found = data or {}
        return {name: found[name] for name in ID_FIELDS if isinstance(found.get(name), str)}
    return {name: _cut(value) for name, value in arguments.items()}


def cut(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1] + "…"


def cut_all(value: Any) -> Any:
    """Every text in `value` cut at `MAX_TEXT`; idempotent."""
    return _cut(value)


def _cut(value: Any) -> Any:
    if isinstance(value, str):
        return cut(value)
    if isinstance(value, list):
        return [_cut(item) for item in value]
    if isinstance(value, dict):
        return {key: _cut(item) for key, item in value.items()}
    return value
