"""Weather from Open-Meteo (ticket P-05).

Only the household's coordinates, rounded to 2 decimals (about 1 km), and its time zone
leave the house. The forecast goes back to the model as data (it phrases the answer in
the family's language). Temperatures are rounded to the degree, as Jarvis says them (Ben's
choice, M1-10); a missing location or an unreachable service is said from the
locales, never invented.

Open-Meteo's free API is for non-commercial use and its data is CC BY 4.0: see
`docs/license-allowlist.md`, external services.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from datetime import date
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from jarvis.services.tool_hub.plugin import (
    Handler,
    PluginServices,
    SharedClient,
    ToolContext,
    ToolOutcome,
)
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

TIMEOUT_S = 5.0
USER_AGENT = "jarvis-home-assistant"  # no contact details

# WMO weather interpretation codes, as Open-Meteo documents them. English data for the
# model, not text for the family.
CONDITIONS = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "dense drizzle",
    56: "light freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    66: "light freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "showers", 82: "violent showers",
    85: "light snow showers", 86: "snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}  # fmt: skip
DAYS = {"today": slice(0, 1), "tomorrow": slice(1, 2), "day_after_tomorrow": slice(2, 3)}


class _Forecast(BaseModel):
    day: Literal["today", "tomorrow", "day_after_tomorrow", "week"]


def create(services: PluginServices) -> Mapping[str, Handler]:
    household = services.config.household
    url = services.config.tools.weather_url
    http = SharedClient(
        services.http_transport, timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT}
    )
    if household.latitude is None or household.longitude is None:
        log.warning(
            "weather: no household location, Jarvis will say so; set "
            "JARVIS__HOUSEHOLD__LATITUDE and JARVIS__HOUSEHOLD__LONGITUDE (2 decimals) in "
            "the .env file of the folder you start Jarvis from"
        )

    async def forecast(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Forecast.model_validate(arguments)
        if household.latitude is None or household.longitude is None:
            speech = t("weather.no_location", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "no household location", speech=speech)
        params = {
            "latitude": f"{household.latitude:.2f}".rstrip("0").rstrip("."),
            "longitude": f"{household.longitude:.2f}".rstrip("0").rstrip("."),
            "timezone": household.timezone,
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,"
            "precipitation",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,precipitation_sum,wind_speed_10m_max",
            "forecast_days": "7",
        }
        try:
            response = await http().get(url, params=params)
            response.raise_for_status()
            body = response.json()
            days = _days(body["daily"])
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            log.warning("Open-Meteo unavailable (%s)", type(exc).__name__)
            speech = t("weather.unavailable", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "Open-Meteo unavailable", speech=speech)

        chosen = days[DAYS[args.day]] if args.day in DAYS else days
        data: dict[str, Any] = {"days": chosen}
        if args.day == "today" and "current" in body:
            data["now"] = _now(body["current"])
        summary = "; ".join(
            f"{d['weekday']} {d['date']}: {d['condition']}, {d['min_c']} to {d['max_c']} °C"
            for d in chosen
        )
        return ToolOutcome(ToolStatus.DONE, summary, data)

    return {"weather.forecast": forecast}


def _days(daily: dict[str, list[Any]]) -> list[dict[str, Any]]:
    return [
        {
            "date": day,
            "weekday": date.fromisoformat(day).strftime("%A"),
            "condition": CONDITIONS.get(daily["weather_code"][index], "unknown"),
            "min_c": _degrees(daily["temperature_2m_min"][index]),
            "max_c": _degrees(daily["temperature_2m_max"][index]),
            "rain_chance_pct": daily["precipitation_probability_max"][index],
            "rain_mm": daily["precipitation_sum"][index],
            "wind_max_kmh": daily["wind_speed_10m_max"][index],
        }
        for index, day in enumerate(daily["time"])
    ]


def _degrees(celsius: float | None) -> int | None:
    """To the nearest degree, halves away from zero (-2.5 gives -3); never -0."""
    if celsius is None:
        return None
    degrees = math.floor(abs(celsius) + 0.5)
    return -degrees if celsius < 0 and degrees else degrees


def _now(current: dict[str, Any]) -> dict[str, Any]:
    return {
        "time": current["time"],
        "temperature_c": _degrees(current["temperature_2m"]),
        "feels_like_c": _degrees(current["apparent_temperature"]),
        "condition": CONDITIONS.get(current["weather_code"], "unknown"),
        "wind_kmh": current["wind_speed_10m"],
    }


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (M2-02)
    from jarvis.services.tool_hub.serve import main

    main("weather", create)
