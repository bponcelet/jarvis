"""Plugin manifests (technical spec, section 10; ADR 0004).

A manifest states what each tool does, what it can change (`side_effect`) and where it
sends data (`egress`): `policy` decides from it and the console shows the family what
leaves the house. Manifests live in `plugins/<id>/manifest.yaml`.

The prototype runs its plugins in the Jarvis process (`transport: in-process`, with an
`entry` "module:function"); MCP servers over stdio come with milestone M2.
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
    # Requests the tool answers, per language: embedded with the description to choose
    # the tools of a turn (M2-01), never shown to the model.
    examples: dict[Language, tuple[Example, ...]] = Field(default_factory=dict)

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
    transport: Literal["stdio", "in-process"]
    command: tuple[str, ...] | None = None  # stdio: the MCP server to start
    entry: str | None = Field(default=None, pattern=r"^[\w.]+:\w+$")  # in-process
    secrets: tuple[str, ...] = ()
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
        return self


def load_manifest(path: Path) -> PluginManifest:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return PluginManifest.model_validate(data)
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


def load_manifests(directory: Path = PLUGINS_DIR) -> list[PluginManifest]:
    """Every `<directory>/<id>/manifest.yaml`, in folder order."""
    return [load_manifest(path) for path in sorted(directory.glob("*/manifest.yaml"))]
