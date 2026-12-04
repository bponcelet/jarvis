"""Audio device listing and selection (ticket P-01)."""

import sys

import pytest

from jarvis.satellite import devices
from jarvis.satellite.devices import AudioDeviceError, AudioSupportMissingError, select_device

from .fakes import device_table


def test_devices_are_read_from_sounddevice_data() -> None:
    table = device_table()

    mic = table.devices[5]
    assert (mic.index, mic.name, mic.host_api) == (
        5,
        "Microphone Array (Realtek(R) Audio)",
        "Windows WASAPI",
    )
    assert (mic.input_channels, mic.output_channels, mic.sample_rate) == (4, 0, 48_000)
    assert table.default_host_api == "MME"
    assert [api.name for api in table.host_apis] == ["MME", "Windows WASAPI"]


# --- Selection ------------------------------------------------------------------------------


def test_no_device_in_config_means_the_default_of_the_host_api() -> None:
    table = device_table()

    assert select_device(table, None, "input", host_api="wasapi").index == 5
    assert select_device(table, None, "output", host_api="wasapi").index == 4
    assert select_device(table, None, "input", host_api=None).index == 1  # system default API


def test_device_by_part_of_its_name_within_the_host_api() -> None:
    table = device_table()

    assert select_device(table, "realtek", "input", host_api="wasapi").index == 5
    assert select_device(table, "USB", "output", host_api="wasapi").index == 7
    # MME truncates names to 31 characters: matching on a part of the name still works.
    assert select_device(table, "usb advanced", "input", host_api="mme").index == 0


def test_device_by_index_ignores_the_host_api() -> None:
    assert select_device(device_table(), 6, "input", host_api="mme").index == 6


def test_ambiguous_name_lists_the_matches() -> None:
    with pytest.raises(AudioDeviceError) as excinfo:
        select_device(device_table(), "microphone", "input", host_api="wasapi")
    message = str(excinfo.value)
    assert "audio.input_device" in message and "ambiguous" in message
    assert "[5] Microphone Array (Realtek(R) Audio)" in message
    assert "[6] Microphone (USB Advanced Audio Device)" in message


def test_unknown_name_lists_the_candidates() -> None:
    with pytest.raises(AudioDeviceError) as excinfo:
        select_device(device_table(), "jabra", "output", host_api="wasapi")
    message = str(excinfo.value)
    assert "audio.output_device" in message and "'jabra'" in message
    assert "[4] Speakers (Realtek(R) Audio)" in message
    assert "Microphone" not in message  # only output devices are candidates


@pytest.mark.parametrize("index", [5, 99])
def test_index_must_be_an_existing_device_of_the_right_kind(index: int) -> None:
    # Device 5 is a microphone, not a speaker; 99 does not exist.
    with pytest.raises(AudioDeviceError, match=r"audio\.output_device"):
        select_device(device_table(), index, "output", host_api=None)


def test_unknown_host_api_lists_the_available_ones() -> None:
    with pytest.raises(AudioDeviceError) as excinfo:
        select_device(device_table(), None, "input", host_api="jack")
    message = str(excinfo.value)
    assert "audio.host_api" in message and "MME" in message and "Windows WASAPI" in message


def test_host_api_without_a_default_device() -> None:
    table = devices.parse_devices(
        [], [{"name": "ALSA", "default_input_device": -1, "default_output_device": -1}], 0
    )
    with pytest.raises(AudioDeviceError, match="no default input device"):
        select_device(table, None, "input", host_api=None)


# --- Listing ----------------------------------------------------------------------------------


def test_listing_shows_inputs_and_outputs_of_the_configured_host_api() -> None:
    table = device_table()
    text = devices.format_table(
        table,
        host_api="wasapi",
        selected={"input": table.devices[6], "output": table.devices[4]},
    )

    inputs, outputs = text.split("Output devices")
    assert "Input devices" in inputs
    assert "Microphone Array (Realtek(R) Audio)" in inputs and "Speakers" not in inputs
    assert "Speakers (USB Advanced Audio Device)" in outputs and "Microphone" not in outputs
    line = next(row for row in inputs.splitlines() if "USB Advanced Audio Device" in row)
    assert ">" in line.split("USB")[0]  # selected by the configuration
    line = next(row for row in inputs.splitlines() if "Realtek" in row)
    assert "*" in line.split("Microphone")[0]  # default of its host API
    assert "48000" in line and "3 ms" in line
    # Other host APIs are summarised, not listed.
    assert "Realtek(R) Au\n" not in text and "--all" in text and "MME" in text


def test_listing_everything() -> None:
    text = devices.format_table(device_table(), host_api="wasapi", selected={}, show_all=True)
    assert "Microphone Array (Realtek(R) Au" in text and "90 ms" in text
    assert "--all" not in text


# --- Missing audio support ------------------------------------------------------------------


def test_query_without_the_voice_extra_gives_an_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # import fails as if not installed
    with pytest.raises(AudioSupportMissingError, match="uv sync --extra voice"):
        devices.query()
