"""Plugin manifests (technical spec, section 10; ADR 0004).

A manifest states what each tool does, what it can change (`side_effect`) and where it
sends data (`egress`): `policy` decides from it and the console shows the family what
leaves the house. Manifests live in `plugins/<id>/manifest.yaml`.

Every plugin of `plugins/` is an MCP server over stdio, started by `tool-hub` with its
`command` (ADR 0004, ADR 0018). `transport: in-process`, with an `entry`
"module:function", is kept for test plugins and for the plugins not moved yet (M2-03).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

PLUGINS_DIR = Path(__file__).resolve().parents[4] / "plugins"

SideEffect = Literal["none", "reversible", "irreversible"]
Language = Annotated[str, StringConstraints(pattern=r"^[a-z]{2}$")]
Example = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
# Sections a plugin may read; never the LLM's or the logs'. `memory` is for the memory
# plugin alone (ADR 0018's exception).
CONFIG_SECTIONS = ("household", "memory", "timers", "tools")
ConfigKey = Annotated[str, StringConstraints(pattern=rf"^({'|'.join(CONFIG_SECTIONS)})\.[a-z_]+$")]

# Sent in the system prompt as is: short, one line, no tag ("<data>", review of M1-15).
Phrase = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, max_length=80, pattern=r"^[^<>\r\n\u2028\u2029\x85]+$"
    ),
]

# Two traps of Ollama 0.21 with Mistral Small 3.2, found in P-05: the call comes back
# empty, with no text and no error.
# - arguments holding a "name" key: use "label";
# - a tool without a required parameter: the model writes nothing after [ARGS].
FORBIDDEN_PARAMETERS = {"name": "Ollama drops calls with a 'name' argument; use 'label'"}
NO_REQUIRED_PARAMETER = (
    "needs at least one required parameter: without one, Mistral writes no arguments "
    "and Ollama drops the call"
)


class ManifestError(ValueError):
    """A manifest cannot be loaded; the message names the file and each problem."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolManifest(_Strict):
    name: str = Field(pattern=r"^[a-z][a-z_]*\.[a-z][a-z_]*$")  # plugin.action
    description: str = Field(min_length=1)
    category: str = Field(min_length=1)  # a row of the permission table (spec, section 7)
    side_effect: SideEffect
    egress: tuple[str, ...] = ()  # hosts that receive data; empty: nothing leaves the house
    parameters: dict[str, Any]
    # A message key of the locales listing phrases separated by |: the tool is offered
    # to the model only when the request holds one of them (memory.remember: P-06).
    offered_when: str | None = Field(default=None, pattern=r"^[a-z_]+(\.[a-z_]+)+$")
    # Another such key: a phrase of `offered_when` found only inside one of its longer
    # phrases does not count ("n'oublie pas" in "n'oublie pas de me rappeler": M2-07).
    outranked_by: str | None = Field(default=None, pattern=r"^[a-z_]+(\.[a-z_]+)+$")
    # Requests the tool answers, per language: embedded with the description to choose
    # the tools of a turn (M2-01), never shown to the model.
    examples: dict[Language, tuple[Example, ...]] = Field(default_factory=dict)
    # The message key of the sentence that restates the call before an irreversible
    # action, filled with its arguments: "Je vide toute la liste {list} : je confirme ?"
    # (M3-06). Never the model's words; without it, `tool.confirm`.
    confirm: str | None = Field(default=None, pattern=r"^[a-z_]+(\.[a-z_]+)+$")
    # The message key of what a parent's phone shows of the call when it waits for their
    # approval, filled with its arguments: "ajouter « {item} » à la liste {list}" (M3-08).
    # Never the model's words; without it, `approval.action` names the tool.
    ask: str | None = Field(default=None, pattern=r"^[a-z_]+(\.[a-z_]+)+$")
    # A hidden tool of the same plugin that only reads, called with the same arguments
    # before the restatement: its data fills the sentence ("courses", the list's own name,
    # not the model's words), and its failure is said instead of asking ("no such list").
    resolve: str | None = Field(default=None, pattern=r"^[a-z][a-z_]*\.[a-z][a-z_]*$")
    # Never offered to the model: "stop", export, erase (ADR 0018). Jarvis calls them itself,
    # through `policy`.
    hidden: bool = False
    # A stdio call that takes longer fails (M2-02).
    timeout_s: float = Field(default=10.0, gt=0, le=120)

    @model_validator(mode="after")
    def _parameters(self) -> ToolManifest:
        if self.parameters.get("type") != "object":
            raise ValueError("parameters must be a JSON Schema of type object")
        for parameter, schema in self.parameters.get("properties", {}).items():
            if parameter in FORBIDDEN_PARAMETERS:
                raise ValueError(f"parameter {parameter!r}: {FORBIDDEN_PARAMETERS[parameter]}")
            # In a YAML flow mapping, a comma cuts the text: "{description: a, b}" gives
            # a key "b" without a value, sent to the model as is.
            if not isinstance(schema, dict) or None in schema.values():
                raise ValueError(
                    f"parameter {parameter!r}: an entry has no value (a comma inside "
                    "{...} in YAML?); write the schema on several lines"
                )
        if not self.parameters.get("required"):
            raise ValueError(f"parameters: {NO_REQUIRED_PARAMETER}")
        return self

    @property
    def model_name(self) -> str:
        """The name the model calls: function names cannot hold dots."""
        return self.name.replace(".", "_")


class PluginManifest(_Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    version: str
    scope: Literal["personal", "household"]
    transport: Literal["stdio", "in-process", "builtin"]  # builtin: Jarvis's own, in code
    command: tuple[str, ...] | None = None  # stdio: the MCP server to start
    entry: str | None = Field(default=None, pattern=r"^[\w.]+:\w+$")  # in-process
    secrets: tuple[str, ...] = ()
    # The settings of Jarvis's configuration the plugin receives, "section.key", and nothing
    # else: a stdio plugin gets them through its environment (ADR 0018).
    config: tuple[ConfigKey, ...] = ()
    # The plugin tells Jarvis about events on `jarvis://events` (ADR 0018).
    events: bool = False
    # The plugin shows external content and filters it for a child (M3-09): only then do
    # its calls carry `jarvis/safe_search`. Others never learn which calls are filtered.
    # Honoured for the repository's plugins only, as `events` (stdio.py).
    safe_search: bool = False
    # The hidden tool that stops its rings, called by "stop" with the ring ids (ADR 0018).
    stop: str | None = None
    # What the plugin lets Jarvis do, per language, for the system prompt (M1-15):
    # "donner la météo". Jarvis is told it can do this, and nothing beyond the
    # plugins loaded and allowed.
    capability: dict[Language, Phrase] = Field(min_length=1)
    tools: tuple[ToolManifest, ...] = Field(min_length=1)
    notes: str | None = None

    @model_validator(mode="after")
    def _transport(self) -> PluginManifest:
        if self.transport == "in-process" and not self.entry:
            raise ValueError("an in-process plugin needs an entry, e.g. jarvis.plugins.x:create")
        if self.transport == "stdio" and not self.command:
            raise ValueError("a stdio plugin needs a command")
        if self.transport == "builtin" and (self.command or self.entry):
            raise ValueError("a built-in plugin has no command nor entry")
        if self.id != "memory" and any(key.startswith("memory.") for key in self.config):
            raise ValueError("only the memory plugin reads the memory's settings (ADR 0018)")
        if self.stop is not None and not any(
            tool.name == self.stop and tool.hidden for tool in self.tools
        ):
            raise ValueError(f"stop: {self.stop!r} is not a hidden tool of this plugin")
        erasers = [tool for tool in self.tools if tool.hidden and tool.name.endswith(".erase")]
        if len(erasers) > 1:
            raise ValueError("a plugin has one hidden erase tool, the one its data rights call")
        for tool in erasers:
            # Run for the right to erasure (M3-06): irreversible, so confirmed and logged
            # before it runs.
            if tool.side_effect != "irreversible":
                raise ValueError(f"{tool.name}: a hidden erase tool is irreversible")
        readers = {
            tool.name: tool.category
            for tool in self.tools
            if tool.hidden and tool.side_effect == "none"
        }
        for tool in self.tools:
            # Decided as the call it serves (M3-06): of the same category, so that the
            # same cell decides both.
            if tool.resolve is not None and readers.get(tool.resolve) != tool.category:
                raise ValueError(
                    f"{tool.name}: resolve: {tool.resolve!r} is not a hidden tool of this "
                    "plugin that only reads, of the same category"
                )
        return self


def load_manifest(path: Path) -> PluginManifest:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        manifest = PluginManifest.model_validate(data)
    except OSError as exc:
        raise ManifestError(f"{path}: cannot read: {exc.strerror}") from None
    except yaml.YAMLError as exc:
        raise ManifestError(f"{path}: invalid YAML: {exc}") from None
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'manifest'}: {error['msg']}"
            for error in exc.errors()
        )
        raise ManifestError(f"{path}: {problems}") from None
    # Jarvis's own control tools are built into the registry (M3-07, ADR 0018 amended):
    # `control` is allowed for every role and `resume` for parents, whatever the cells.
    if manifest.transport == "builtin":
        raise ManifestError(f"{path}: a plugin folder cannot be built in")
    if manifest.id == "control" or any(
        tool.category in ("control", "resume") or tool.name.startswith("control.")
        for tool in manifest.tools
    ):
        raise ManifestError(f"{path}: the control id, names and category are Jarvis's own")
    return manifest


def load_manifests(directory: Path = PLUGINS_DIR) -> list[PluginManifest]:
    """Every `<directory>/<id>/manifest.yaml`, in folder order."""
    return [load_manifest(path) for path in sorted(directory.glob("*/manifest.yaml"))]
