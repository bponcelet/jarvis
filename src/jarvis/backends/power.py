"""The machine's power state, read before measuring latency (ticket M1-03).

Vendor- and OS-specific commands live here (AGENTS rule 1): `nvidia-smi` for an NVIDIA
GPU, `powercfg` for the Windows power scheme. A laptop's quiet profile caps the GPU and
skews every timing, and the scheme's name alone is no proof: the power limit the GPU
enforces is (33 W instead of 95 W on the dev laptop, in "Turbo", on mains), and so is its
power draw during a generation. Anything unreadable is None; nothing here raises.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Runner = Callable[[Sequence[str]], str | None]

TIMEOUT_S = 5.0
_SCHEME_NAME = re.compile(r"\(([^()]+)\)\s*$")


@dataclass(frozen=True)
class GpuState:
    pstate: str  # P0 is full speed, P8 idle
    power_w: float
    clock_mhz: float
    power_limit_w: float | None = None  # enforced now: the laptop may lower it at any time


def run_command(command: Sequence[str]) -> str | None:
    """The command's output, or None if it is missing, fails or hangs."""
    try:
        done = subprocess.run(
            list(command), capture_output=True, text=True, timeout=TIMEOUT_S, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


def gpu_state(hardware: str, run: Runner = run_command) -> GpuState | None:
    """The GPU's performance state, power draw, clock and power limit; NVIDIA only for now."""
    if hardware != "nvidia-cuda":
        return None
    output = run(
        [
            "nvidia-smi",
            "--query-gpu=pstate,power.draw,clocks.sm,enforced.power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return None
    fields = [field.strip() for field in output.splitlines()[0].split(",")]
    if len(fields) != 4:
        return None
    try:
        state = GpuState(fields[0], float(fields[1]), float(fields[2]))
    except ValueError:  # "[N/A]" on some laptops
        return None
    try:
        return GpuState(state.pstate, state.power_w, state.clock_mhz, float(fields[3]))
    except ValueError:
        return state


def power_scheme(run: Runner = run_command, *, platform: str = sys.platform) -> str | None:
    """The active Windows power scheme ("Silent", "Performance", "Turbo"...)."""
    if platform != "win32":
        return None
    output = run(["powercfg", "/getactivescheme"])
    match = _SCHEME_NAME.search(output.strip()) if output else None
    return match.group(1) if match else None
