"""The tool-selection suite (ticket M2-01): real tools plus decoys, the expected one kept."""

from __future__ import annotations

from pathlib import Path

from jarvis.backends.fake import FakeEmbedder
from jarvis.evals import selection
from jarvis.evals.tools import Case, Expect
from jarvis.services.tool_hub.manifest import PLUGINS_DIR, load_manifests


def case(text: str, tool: str | None) -> Case:
    return Case(category="timers", input=text, expect=Expect(tool=tool))


def test_the_decoys_are_valid_and_new() -> None:
    decoys = selection.load_decoys()
    real = {tool.name for manifest in load_manifests(PLUGINS_DIR) for tool in manifest.tools}
    names = {tool.name for manifest in decoys for tool in manifest.tools}
    assert len(names) == 2 and not names & real  # lists and alarms are real (M2-05, M2-06)


async def test_the_expected_tool_is_offered_or_reported() -> None:
    tools = selection.registry(FakeEmbedder(), selection.load_decoys())
    cases = [
        case("Add milk to the shopping list", "list.add"),
        case("Weather forecast for tomorrow", "weather.forecast"),
        case("Bonjour", None),  # no tool expected: not judged
        case("Call my sister", "phone.call"),  # not loaded: not judged
    ]
    ticks = iter(range(100))
    run = await selection.run_selection(tools, cases, clock=lambda: next(ticks) / 1000)
    assert (run.tools, run.budget, run.cases, run.found) == (16, 8, 2, 2) and run.misses == []
    assert len(run.texts) == 12
    assert run.median_ms == 1.0
    assert "16 tools, 8 per turn, 2 cases" in selection.report(run)


async def test_a_miss_names_what_was_offered() -> None:
    tools = selection.registry(FakeEmbedder(), selection.load_decoys(), max_per_turn=1)
    run = await selection.run_selection(tools, [case("Add milk to the shopping list", "time.now")])
    assert run.found == 0 and run.misses[0].expected == "time_now"
    assert run.misses[0].offered == ["list_add"]


def test_each_run_is_one_line(tmp_path: Path) -> None:
    run = selection.SelectionRun(
        tools=16, budget=8, texts="abc", cases=4, found=3, median_ms=2.0, p95_ms=3.5
    )
    path = tmp_path / "selection.md"
    selection.save(run, "e5", path)
    selection.save(run, "e5", path)
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if "| e5 |" in line]
    assert len(rows) == 2 and "| 8 | abc | 4 | 3/4 (75.0%)" in rows[0]
