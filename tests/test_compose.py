"""Static checks of compose.yaml, without Docker (ticket M0-06)."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE: dict[str, Any] = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
SERVICES: dict[str, dict[str, Any]] = COMPOSE["services"]
INFRASTRUCTURE = ["postgres", "valkey", "searxng", "kiwix"]


def test_the_four_infrastructure_services_start_by_default() -> None:
    assert sorted(SERVICES) == sorted(INFRASTRUCTURE)
    assert all("profiles" not in service for service in SERVICES.values())


@pytest.mark.parametrize("name", INFRASTRUCTURE)
def test_service_has_a_healthcheck(name: str) -> None:
    assert SERVICES[name]["healthcheck"]["test"]


@pytest.mark.parametrize("name", INFRASTRUCTURE)
def test_ports_are_bound_to_localhost_only(name: str) -> None:
    ports = SERVICES[name].get("ports", [])
    assert ports, f"{name} publishes no port"
    assert all(str(port).startswith("127.0.0.1:") for port in ports)


@pytest.mark.parametrize("name", INFRASTRUCTURE)
def test_images_are_pinned(name: str) -> None:
    image = SERVICES[name]["image"]
    tag = image.rsplit(":", 1)[-1] if ":" in image.split("/")[-1] else ""
    assert re.match(r"\d", tag), f"{name}: pin a version, not {image!r}"


def test_postgres_and_valkey_keep_their_data_in_named_volumes() -> None:
    for name, mount in [("postgres", "/var/lib/postgresql/data"), ("valkey", "/data")]:
        volume = next(v for v in SERVICES[name]["volumes"] if v.endswith(f":{mount}"))
        assert volume.split(":")[0] in COMPOSE["volumes"], name
    assert "--appendonly" in SERVICES["valkey"]["command"]


def test_searxng_config_is_mounted_read_only() -> None:
    # Mounting the whole folder would let the entrypoint chown and write into the repository.
    assert SERVICES["searxng"]["volumes"] == ["./searxng/settings.yml:/etc/searxng/settings.yml:ro"]


def test_kiwix_serves_zim_files_from_data_kiwix_read_only() -> None:
    assert SERVICES["kiwix"]["volumes"] == ["./data/kiwix:/data:ro"]


@pytest.mark.parametrize(
    ("service", "variable"),
    [("postgres", "POSTGRES_PASSWORD"), ("searxng", "SEARXNG_SECRET")],
)
def test_secrets_come_from_env_with_a_dev_only_default(service: str, variable: str) -> None:
    value = SERVICES[service]["environment"][variable]
    assert re.fullmatch(rf"\$\{{{variable}:-[^}}]*dev-only[^}}]*\}}", value), value


def test_searxng_settings_hold_no_secret_and_allow_json() -> None:
    settings = yaml.safe_load((ROOT / "searxng" / "settings.yml").read_text(encoding="utf-8"))
    assert "secret_key" not in settings.get("server", {})
    assert "json" in settings["search"]["formats"]
