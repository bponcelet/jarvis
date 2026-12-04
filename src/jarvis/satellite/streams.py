"""sounddevice adapter: the only module that opens PortAudio streams (ticket P-01).

Streams always open at the device's native rate; conversion to and from other
rates happens in Python (`jarvis.shared.resample`), so behaviour is the same
with every host API. Callbacks run on PortAudio's real-time thread: they only
copy data and must return quickly.

Tests replace `open_input` and `open_output` with fakes (no sound card needed).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from jarvis.satellite.devices import (
    INSTALL_HINT,
    AudioDevice,
    AudioDeviceError,
    AudioSupportMissingError,
)

log = logging.getLogger(__name__)

BLOCK_S = 0.02
"""Input block duration: 20 ms keeps key-release precision without much overhead."""

InputCallback = Callable[[npt.NDArray[np.float32]], None]
"""Receives a (frames, channels) block, owned by the callee."""
OutputCallback = Callable[[npt.NDArray[np.float32]], None]
"""Fills a mono (frames,) buffer in place."""


class Stream(Protocol):
    def start(self) -> None: ...

    def close(self) -> None: ...


class InputOpener(Protocol):
    def __call__(self, device: AudioDevice, *, on_block: InputCallback) -> Stream: ...


class OutputOpener(Protocol):
    def __call__(self, device: AudioDevice, *, fill: OutputCallback) -> Stream: ...


def _sounddevice() -> Any:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise AudioSupportMissingError(f"{INSTALL_HINT} ({exc})") from None
    return sd


def _channels(sd: Any, device: AudioDevice, *, output: bool) -> int:
    """Mono if the device accepts it; otherwise all its channels (WASAPI microphone arrays)."""
    check = sd.check_output_settings if output else sd.check_input_settings
    try:
        check(device=device.index, channels=1, samplerate=device.sample_rate, dtype="float32")
        return 1
    except sd.PortAudioError:
        return device.output_channels if output else device.input_channels


class _CountedInput:
    """Input stream that counts overflows (audio dropped because it was not read in time)."""

    def __init__(self, device: AudioDevice) -> None:
        self.device = device
        self.overflows = 0
        self.stream: Any = None

    def start(self) -> None:
        self.stream.start()

    def close(self) -> None:
        self.stream.close()
        if self.overflows:
            log.warning(
                "%s: %d input overflows, audio was dropped", self.device.label(), self.overflows
            )


def open_input(device: AudioDevice, *, on_block: InputCallback) -> Stream:
    sd = _sounddevice()
    counted = _CountedInput(device)

    def callback(indata: Any, frames: int, time: Any, status: Any) -> None:
        if status.input_overflow:
            counted.overflows += 1
            if counted.overflows == 1:
                log.warning("%s: input overflow, audio was dropped", device.label())
        on_block(indata.copy())  # PortAudio reuses its buffer

    try:
        counted.stream = sd.InputStream(
            device=device.index,
            samplerate=device.sample_rate,
            channels=_channels(sd, device, output=False),
            dtype="float32",
            blocksize=round(device.sample_rate * BLOCK_S),
            latency="low",
            callback=callback,
        )
    except sd.PortAudioError as exc:
        raise AudioDeviceError(f"cannot open {device.label()} ({device.host_api}): {exc}") from None
    return counted


def open_output(device: AudioDevice, *, fill: OutputCallback) -> Stream:
    sd = _sounddevice()
    channels = _channels(sd, device, output=True)

    def callback(outdata: Any, frames: int, time: Any, status: Any) -> None:
        mono = np.empty(frames, dtype=np.float32)
        fill(mono)
        outdata[:] = mono[:, None]  # same signal on every channel

    try:
        stream: Stream = sd.OutputStream(
            device=device.index,
            samplerate=device.sample_rate,
            channels=channels,
            dtype="float32",
            latency="low",
            callback=callback,
        )
    except sd.PortAudioError as exc:
        raise AudioDeviceError(f"cannot open {device.label()} ({device.host_api}): {exc}") from None
    return stream
