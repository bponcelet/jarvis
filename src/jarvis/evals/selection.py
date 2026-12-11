"""Does choosing the tools of a turn keep the right one? (ticket M2-01)

The real tools plus the decoys of `evals/selection/decoys.yaml` (the planned M2 plugins)
exceed a budget of 8 (a stress test: Jarvis offers 16 since M2-05), so the registry
chooses by embeddings. For each case of the
tool-calling suite that expects a tool, the expected tool must be among those offered.
Only the embedding model runs: no language model, no tool, no network after its download.
"""

from __future__ import annotations

import hashlib
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from jarvis.evals.tools import Case
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.manifest import PLUGINS_DIR, PluginManifest, load_manifests
from jarvis.services.tool_hub.plugin import Handler, ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.engines import Embedder

DECOYS = Path("evals/selection/decoys.yaml")
RESULTS = Path("evals/results/selection.md")


async def no_handler(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
    raise AssertionError("the selection suite never runs a tool")


@dataclass
class Miss:
    input: str
    expected: str
    offered: list[str]


@dataclass
class SelectionRun:
    tools: int
    budget: int
    texts: str  # hash of every tool as embedded: descriptions, examples, decoys
    cases: int
    found: int
    median_ms: float
    p95_ms: float
    misses: list[Miss] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.found / self.cases if self.cases else 0.0


# A stress test: 8 of the 16 real and decoy tools, though Jarvis offers 16 (M2-05).
BUDGET = 8


def load_decoys(path: Path = DECOYS) -> list[PluginManifest]:
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [PluginManifest.model_validate(entry) for entry in entries]


def registry(
    embedder: Embedder,
    decoys: Sequence[PluginManifest],
    *,
    directory: Path = PLUGINS_DIR,
    max_per_turn: int = BUDGET,
) -> ToolRegistry:
    """Every real and decoy tool, allowed for everyone, with handlers that never run."""
    plugins: list[tuple[PluginManifest, Mapping[str, Handler]]] = [
        (manifest, {tool.name: no_handler for tool in manifest.tools})
        for manifest in [*load_manifests(directory), *decoys]
    ]
    return ToolRegistry(
        Policy(default_role="parent"), plugins, embedder=embedder, max_per_turn=max_per_turn
    )


async def run_selection(
    tools: ToolRegistry,
    cases: Sequence[Case],
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> SelectionRun:
    await tools.warm_up()
    known = {spec.name for spec in tools.specs(None)}
    found, timings, misses = 0, [], []
    judged = [
        case
        for case in cases
        if case.expect.tool is not None and case.expect.tool.replace(".", "_") in known
    ]
    for case in judged:
        assert case.expect.tool is not None
        expected = case.expect.tool.replace(".", "_")
        started = clock()
        offered = [spec.name for spec in await tools.offered(None, case.input, case.lang)]
        timings.append((clock() - started) * 1000)
        if expected in offered:
            found += 1
        else:
            misses.append(Miss(case.input, expected, offered))
    embedded = "\n".join(f"{name}: {tools.passage(name)}" for name in sorted(known))
    return SelectionRun(
        tools=len(known),
        budget=tools.max_per_turn,
        texts=hashlib.sha256(embedded.encode()).hexdigest()[:12],
        cases=len(judged),
        found=found,
        median_ms=statistics.median(timings) if timings else 0.0,
        p95_ms=sorted(timings)[int(len(timings) * 0.95)] if timings else 0.0,
        misses=misses,
    )


def report(run: SelectionRun) -> str:
    lines = [
        f"{run.tools} tools, {run.budget} per turn, {run.cases} cases: expected tool offered in "
        f"{run.found}/{run.cases} ({run.recall:.1%}); choosing took "
        f"{run.median_ms:.1f} ms median, {run.p95_ms:.1f} ms p95"
    ]
    lines += [f"- {miss.input!r}: {miss.expected} not in {miss.offered}" for miss in run.misses]
    return "\n".join(lines)


def save(run: SelectionRun, model: str, path: Path = RESULTS) -> Path:
    """One line per run in a Markdown table, as the other suites."""
    if not path.exists():
        path.write_text(
            "# Tool selection (M2-01)\n\n"
            "`jarvis eval selection`: real tools plus the decoys of the planned plugins; "
            'the expected tool must be among those offered ("Budget" per turn). "Texts" is a '
            "hash of every tool as embedded (descriptions, examples, decoys).\n\n"
            "| Date (UTC) | Embedding model | Tools | Budget | Texts | Cases | Recall | Median "
            "| p95 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
            encoding="utf-8",
        )
    when = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")
    with path.open("a", encoding="utf-8") as file:
        file.write(
            f"| {when} | {model} | {run.tools} | {run.budget} | {run.texts} | {run.cases} "
            f"| {run.found}/{run.cases} "
            f"({run.recall:.1%}) | {run.median_ms:.1f} ms | {run.p95_ms:.1f} ms |\n"
        )
    return path
