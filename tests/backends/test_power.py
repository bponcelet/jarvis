"""The machine's power state, read before measuring latency (ticket M1-03)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from jarvis.backends import power
from jarvis.backends.power import GpuState


def answering(text: str | None) -> power.Runner:
    def run(command: Sequence[str]) -> str | None:
        answering.commands.append(list(command))  # type: ignore[attr-defined]
        return text

    answering.commands = []  # type: ignore[attr-defined]
    return run


def test_the_nvidia_gpu_state_is_read_with_nvidia_smi() -> None:
    run = answering("P0, 104.53, 2407, 95.00\n")
    assert power.gpu_state("nvidia-cuda", run) == GpuState("P0", 104.53, 2407.0, 95.0)
    (command,) = answering.commands  # type: ignore[attr-defined]
    assert command[0] == "nvidia-smi"
    assert "--query-gpu=pstate,power.draw,clocks.sm,enforced.power.limit" in command


def test_an_unknown_power_limit_keeps_the_rest() -> None:
    run = answering("P8, 7.35, 225, [N/A]")
    assert power.gpu_state("nvidia-cuda", run) == GpuState("P8", 7.35, 225.0, None)


@pytest.mark.parametrize("output", [None, "", "garbage", "P0, 104, 2407", "P0, [N/A], 2407, 95.00"])
def test_an_unreadable_gpu_state_is_none(output: str | None) -> None:
    assert power.gpu_state("nvidia-cuda", answering(output)) is None


@pytest.mark.parametrize("hardware", ["cpu", "amd-rocm", "apple-metal", "vulkan"])
def test_other_hardware_has_no_gpu_state_yet(hardware: str) -> None:
    run = answering("P0, 104.53, 2407, 95.00")
    assert power.gpu_state(hardware, run) is None
    assert answering.commands == []  # type: ignore[attr-defined]


def test_the_windows_power_scheme_is_its_name() -> None:
    output = "Power Scheme GUID: 6fecc5ae-f350-48a5-b669-b472cb895ccf  (Turbo)\n"
    assert power.power_scheme(answering(output), platform="win32") == "Turbo"
    assert answering.commands == [["powercfg", "/getactivescheme"]]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("output", "platform"), [(None, "win32"), ("no name", "win32"), ("(Turbo)", "linux")]
)
def test_an_unknown_power_scheme_is_none(output: str | None, platform: str) -> None:
    assert power.power_scheme(answering(output), platform=platform) is None


def test_a_missing_command_reads_as_none() -> None:
    assert power.run_command(["a-command-that-does-not-exist-jarvis"]) is None
