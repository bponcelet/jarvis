"""Audio devices: listing for `jarvis devices` and selection from the `audio` config (P-01).

PortAudio (through sounddevice) shows each physical device once per host API
(on Windows: MME, DirectSound, WASAPI, WDM-KS), with a different index, name
length, native rate and latency. A device is therefore chosen within a host API:
by index, by part of its name, or as the host API's default.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from jarvis.shared.engines import EngineUnavailableError

Kind = Literal["input", "output"]

INSTALL_HINT = "audio support is not installed: run `uv sync --extra voice`"


class AudioDeviceError(EngineUnavailableError):
    """No usable audio device; the message is meant for the operator."""


class AudioSupportMissingError(AudioDeviceError):
    """sounddevice (the `voice` extra) or the PortAudio library is missing."""


@dataclass(frozen=True, slots=True)
class AudioDevice:
    index: int
    name: str
    host_api: str
    input_channels: int
    output_channels: int
    sample_rate: int
    """Native (default) rate: streams open at this rate and audio is resampled in Python."""
    input_latency_s: float
    output_latency_s: float

    def channels(self, kind: Kind) -> int:
        return self.input_channels if kind == "input" else self.output_channels

    def latency_s(self, kind: Kind) -> float:
        return self.input_latency_s if kind == "input" else self.output_latency_s

    def label(self) -> str:
        return f"[{self.index}] {self.name}"


@dataclass(frozen=True, slots=True)
class HostApi:
    name: str
    default_input: int | None
    default_output: int | None

    def default(self, kind: Kind) -> int | None:
        return self.default_input if kind == "input" else self.default_output


@dataclass(frozen=True, slots=True)
class DeviceTable:
    devices: tuple[AudioDevice, ...]
    host_apis: tuple[HostApi, ...]
    default_host_api: str

    def host_api(self, name: str) -> HostApi:
        return next(api for api in self.host_apis if api.name == name)


def parse_devices(
    devices: Sequence[Mapping[str, Any]],
    host_apis: Sequence[Mapping[str, Any]],
    default_host_api: int,
) -> DeviceTable:
    """Build a table from `sounddevice.query_devices()` and `query_hostapis()` data."""
    apis = tuple(
        HostApi(
            name=str(api["name"]),
            default_input=int(api["default_input_device"])
            if api["default_input_device"] >= 0
            else None,
            default_output=int(api["default_output_device"])
            if api["default_output_device"] >= 0
            else None,
        )
        for api in host_apis
    )
    table = tuple(
        AudioDevice(
            index=index,
            name=str(device["name"]),
            host_api=apis[device["hostapi"]].name,
            input_channels=int(device["max_input_channels"]),
            output_channels=int(device["max_output_channels"]),
            sample_rate=round(device["default_samplerate"]),
            input_latency_s=float(device["default_low_input_latency"]),
            output_latency_s=float(device["default_low_output_latency"]),
        )
        for index, device in enumerate(devices)
    )
    return DeviceTable(table, apis, apis[default_host_api].name)


def query() -> DeviceTable:
    """Read the devices of this machine. Raises `AudioSupportMissingError` without sounddevice."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:  # OSError: PortAudio library not found (Linux)
        raise AudioSupportMissingError(f"{INSTALL_HINT} ({exc})") from None
    host_apis = sd.query_hostapis()
    devices = sd.query_devices()
    try:
        default = int(sd.query_devices(kind="input")["hostapi"])
    except sd.PortAudioError:  # no input device at all
        default = 0
    return parse_devices(devices, host_apis, default)


def resolve_host_api(table: DeviceTable, wanted: str | None) -> HostApi:
    """The host API named (in part, any case) by `wanted`, or the system default."""
    if wanted is None:
        return table.host_api(table.default_host_api)
    matches = [api for api in table.host_apis if wanted.casefold() in api.name.casefold()]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(api.name for api in table.host_apis)
    problem = "matches several host APIs" if matches else "matches no host API"
    raise AudioDeviceError(f"audio.host_api: {wanted!r} {problem}; available: {available}")


def select_device(
    table: DeviceTable, wanted: int | str | None, kind: Kind, *, host_api: str | None
) -> AudioDevice:
    """Pick the device configured as `audio.<kind>_device`.

    An index selects that device in any host API; a name selects the only
    device of `host_api` whose name contains it (any case); None selects the
    default device of `host_api`.
    """
    setting = f"audio.{kind}_device"
    if isinstance(wanted, int):
        device = next((d for d in table.devices if d.index == wanted), None)
        if device is None or device.channels(kind) == 0:
            raise AudioDeviceError(
                f"{setting}: {wanted} is not an {kind} device; "
                f"run `uv run jarvis devices --all` to see the indexes"
            )
        return device

    api = resolve_host_api(table, host_api)
    if wanted is None:
        index = api.default(kind)
        if index is None:
            raise AudioDeviceError(f"{setting}: {api.name} has no default {kind} device")
        return table.devices[index]

    candidates = [d for d in table.devices if d.host_api == api.name and d.channels(kind) > 0]
    matches = [d for d in candidates if wanted.casefold() in d.name.casefold()]
    if len(matches) == 1:
        return matches[0]
    if matches:
        problem, listed = "is ambiguous; it matches", matches
    else:
        problem, listed = "matches no device; candidates are", candidates
    names = "; ".join(d.label() for d in listed)
    raise AudioDeviceError(f"{setting}: {wanted!r} in {api.name} {problem}: {names}")


def format_table(
    table: DeviceTable,
    *,
    host_api: str | None,
    selected: Mapping[Kind, AudioDevice],
    show_all: bool = False,
) -> str:
    """Text for `jarvis devices`: inputs then outputs, defaults and the configured choice marked."""
    api = resolve_host_api(table, host_api)
    shown = [d for d in table.devices if show_all or d.host_api == api.name]
    defaults = {
        (kind, index)
        for host in table.host_apis
        for kind, index in (("input", host.default_input), ("output", host.default_output))
    }
    chosen = {(kind, device.index) for kind, device in selected.items()}

    def row(
        mark: str, idx: object, host: object, ch: object, rate: object, lat: str, name: str
    ) -> str:
        return f"  {mark:<2}  {idx!s:>4}  {host!s:<20}  {ch!s:>2}  {rate!s:>5}  {lat:>7}  {name}"

    lines = [f"Host API: {api.name} (audio.host_api)" if not show_all else "All host APIs"]
    for kind in ("input", "output"):
        lines += ["", f"{kind.capitalize()} devices"]
        lines.append(row("", "idx", "host API", "ch", "rate", "latency", "name"))
        for d in shown:
            if d.channels(kind) == 0:
                continue
            mark = (">" if (kind, d.index) in chosen else " ") + (
                "*" if (kind, d.index) in defaults else " "
            )
            latency = f"{d.latency_s(kind) * 1000:.0f} ms"
            lines.append(
                row(mark, d.index, d.host_api, d.channels(kind), d.sample_rate, latency, d.name)
            )
    lines += ["", "> selected by the configuration   * default device of its host API"]
    if not show_all:
        others = sorted({d.host_api for d in table.devices} - {api.name})
        if others:
            lines.append(
                f"Other host APIs ({', '.join(others)}) are hidden: `uv run jarvis devices --all`"
            )
    lines.append(
        "Choose with audio.host_api, audio.input_device and audio.output_device "
        "(index or part of the name) in the configuration file."
    )
    return "\n".join(lines)
