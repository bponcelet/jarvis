"""Test doubles for the sound card and the keyboard: no microphone, speaker or key hook."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from jarvis.satellite.devices import AudioDevice, DeviceTable, parse_devices
from jarvis.satellite.streams import InputCallback, OutputCallback


def _device(
    name: str, api: int, *, inputs: int = 0, outputs: int = 0, rate: float = 48_000.0
) -> dict[str, Any]:
    latency = 0.09 if api == 0 else 0.003
    return {
        "name": name,
        "hostapi": api,
        "max_input_channels": inputs,
        "max_output_channels": outputs,
        "default_samplerate": rate,
        "default_low_input_latency": latency,
        "default_low_output_latency": latency,
    }


# Shaped like sounddevice.query_hostapis() / query_devices() on Ben's laptop (subset).
HOST_APIS = [
    {"name": "MME", "default_input_device": 1, "default_output_device": 3},
    {"name": "Windows WASAPI", "default_input_device": 5, "default_output_device": 4},
]
DEVICES = [
    _device("Microphone (USB Advanced Audio", 0, inputs=1, rate=44_100),
    _device("Microphone Array (Realtek(R) Au", 0, inputs=4, rate=44_100),
    _device("Speakers (USB Advanced Audio De", 0, outputs=2, rate=44_100),
    _device("Speakers (Realtek(R) Audio)", 0, outputs=2, rate=44_100),
    _device("Speakers (Realtek(R) Audio)", 1, outputs=2),
    _device("Microphone Array (Realtek(R) Audio)", 1, inputs=4),
    _device("Microphone (USB Advanced Audio Device)", 1, inputs=1),
    _device("Speakers (USB Advanced Audio Device)", 1, outputs=2),
]


def device_table() -> DeviceTable:
    return parse_devices(DEVICES, HOST_APIS, default_host_api=0)


class FakeStream:
    def __init__(self) -> None:
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True


class FakeInput:
    """Opens fake input streams; `feed` plays the role of the PortAudio thread."""

    def __init__(self) -> None:
        self.stream = FakeStream()
        self.device: AudioDevice | None = None
        self._on_block: InputCallback | None = None

    def __call__(self, device: AudioDevice, *, on_block: InputCallback) -> FakeStream:
        self.device = device
        self._on_block = on_block
        return self.stream

    def feed(self, block: np.ndarray) -> None:
        """Deliver one (frames, channels) block, as sounddevice does."""
        assert self._on_block is not None and self.stream.started
        self._on_block(block.astype(np.float32).reshape(len(block), -1))


class FakeOutput:
    """Opens fake output streams; `pull` plays the role of the sound card asking for frames."""

    def __init__(self) -> None:
        self.stream = FakeStream()
        self.device: AudioDevice | None = None
        self._fill: OutputCallback | None = None

    def __call__(self, device: AudioDevice, *, fill: OutputCallback) -> FakeStream:
        self.device = device
        self._fill = fill
        return self.stream

    def pull(self, frames: int) -> np.ndarray:
        assert self._fill is not None and self.stream.started
        out = np.full(frames, np.nan, dtype=np.float32)
        self._fill(out)
        return out


class FakeKeys:
    """Push-to-talk key listener driven by the test."""

    def __init__(self) -> None:
        self.on_down: Callable[[], None] | None = None
        self.on_up: Callable[[], None] | None = None
        self.stopped = False

    def start(self, on_down: Callable[[], None], on_up: Callable[[], None]) -> None:
        self.on_down, self.on_up = on_down, on_up

    def stop(self) -> None:
        self.stopped = True

    def press(self) -> None:
        assert self.on_down is not None
        self.on_down()

    def release(self) -> None:
        assert self.on_up is not None
        self.on_up()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
