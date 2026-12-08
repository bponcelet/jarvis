"""Weather plugin (ticket P-05): Open-Meteo, only approximate coordinates leave the house."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from jarvis.plugins.weather import create
from jarvis.services.tool_hub.plugin import PluginServices, ToolContext
from jarvis.shared.config import HouseholdSettings, JarvisConfig, LLMSettings
from jarvis.shared.events import ToolStatus

CONTEXT = ToolContext(call_id="call_1", conversation_id="conv_1", profile_id=None, lang="fr")

FORECAST = {
    "timezone": "Europe/Brussels",
    "current": {
        "time": "2026-12-06T19:00",
        "temperature_2m": 4.8,
        "apparent_temperature": 2.1,
        "weather_code": 3,
        "wind_speed_10m": 7.2,
        "precipitation": 0.0,
    },
    "daily": {
        "time": [f"2026-12-{day:02d}" for day in range(6, 13)],
        "weather_code": [3, 61, 51, 55, 0, 95, 71],
        "temperature_2m_max": [5.3, 6.6, 3.7, 9.4, 10.5, 6.8, 3.7],
        "temperature_2m_min": [3.7, 3.3, 3.0, 3.0, 5.7, 2.4, -1.0],
        "precipitation_probability_max": [10, 80, 40, 60, 0, 90, 70],
        "precipitation_sum": [0.0, 6.2, 0.4, 2.0, 0.0, 12.5, 3.0],
        "wind_speed_10m_max": [12.0, 25.3, 10.1, 14.0, 8.0, 40.2, 20.0],
    },
}


class OpenMeteo:
    """Answers like Open-Meteo; records each request."""

    def __init__(self, *, status: int = 200, fail: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self.status, self.fail = status, fail

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail:
            raise httpx.ConnectError("no network", request=request)
        return httpx.Response(self.status, json=FORECAST if self.status == 200 else {})


def handler(api: OpenMeteo, *, located: bool = True) -> Any:
    household = (
        HouseholdSettings(latitude=50.8467, longitude=4.3525) if located else HouseholdSettings()
    )
    config = JarvisConfig(llm=LLMSettings(model="m"), household=household)
    services = PluginServices(config=config, http_transport=httpx.MockTransport(api))
    return create(services)["weather.forecast"]


async def test_only_rounded_coordinates_leave_the_house() -> None:
    api = OpenMeteo()
    await handler(api)({"day": "tomorrow"}, CONTEXT)

    (request,) = api.requests
    assert request.url.host == "api.open-meteo.com"
    assert request.url.params["latitude"] == "50.85"
    assert request.url.params["longitude"] == "4.35"
    assert request.url.params["timezone"] == "Europe/Brussels"
    assert "@" not in request.headers.get("user-agent", "")  # no contact details sent
    assert set(request.url.params) == {
        "latitude", "longitude", "timezone", "current", "daily", "forecast_days",
    }  # fmt: skip


async def test_tomorrow() -> None:
    outcome = await handler(OpenMeteo())({"day": "tomorrow"}, CONTEXT)

    assert outcome.status is ToolStatus.DONE and outcome.speech is None  # the model phrases it
    (day,) = outcome.data["days"]
    assert day["date"] == "2026-12-07" and day["weekday"] == "Monday"
    assert day["condition"] == "light rain"
    assert (day["min_c"], day["max_c"]) == (3, 7)  # to the degree, as spoken (M1-10)
    assert (day["rain_chance_pct"], day["rain_mm"], day["wind_max_kmh"]) == (80, 6.2, 25.3)
    assert "Monday" in outcome.summary and "light rain" in outcome.summary


async def test_today_includes_the_current_weather() -> None:
    outcome = await handler(OpenMeteo())({"day": "today"}, CONTEXT)
    assert outcome.data["now"] == {
        "time": "2026-12-06T19:00",
        "temperature_c": 5,
        "feels_like_c": 2,
        "condition": "overcast",
        "wind_kmh": 7.2,
    }
    assert [day["date"] for day in outcome.data["days"]] == ["2026-12-06"]


async def test_the_week() -> None:
    outcome = await handler(OpenMeteo())({"day": "week"}, CONTEXT)
    days = outcome.data["days"]
    assert len(days) == 7 and days[5]["condition"] == "thunderstorm"
    assert days[6]["condition"] == "light snow"


async def test_without_coordinates_jarvis_says_so() -> None:
    api = OpenMeteo()
    outcome = await handler(api, located=False)({"day": "today"}, CONTEXT)
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je ne connais pas encore l'adresse de la maison pour la météo."
    assert api.requests == []  # nothing sent


def test_a_missing_location_is_reported_at_startup(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="jarvis.plugins.weather"):
        handler(OpenMeteo(), located=False)
    (record,) = caplog.records
    assert "JARVIS__HOUSEHOLD__LATITUDE" in record.getMessage()
    assert ".env" in record.getMessage()


def test_a_known_location_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="jarvis.plugins.weather"):
        handler(OpenMeteo())
    assert "50.8" not in caplog.text and "4.35" not in caplog.text


@pytest.mark.parametrize("api", [OpenMeteo(status=500), OpenMeteo(fail=True)])
async def test_an_unreachable_service_is_said_not_invented(api: OpenMeteo) -> None:
    outcome = await handler(api)({"day": "today"}, CONTEXT)
    assert outcome.status is ToolStatus.FAILED
    assert outcome.speech == "Je n'arrive pas à obtenir la météo pour le moment."


async def test_an_unknown_day_is_refused() -> None:
    with pytest.raises(ValidationError):
        await handler(OpenMeteo())({"day": "next year"}, CONTEXT)


@pytest.mark.parametrize(
    ("celsius", "degrees"),
    [(-1.8, -2), (-2.6, -3), (-2.5, -3), (2.5, 3), (-0.4, 0), (0.5, 1), (12.0, 12)],
)
def test_temperatures_are_rounded_to_the_degree(celsius: float, degrees: int) -> None:
    # Ben's choice (M1-10): halves away from zero, and never "-0".
    from jarvis.plugins.weather import _degrees

    rounded = _degrees(celsius)
    assert rounded == degrees and isinstance(rounded, int)
    assert str(rounded) != "-0"


def test_a_missing_temperature_stays_missing() -> None:
    from jarvis.plugins.weather import _degrees

    assert _degrees(None) is None  # Open-Meteo may send null: not a failed forecast
