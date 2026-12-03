"""Infrastructure services running in Docker (ticket M0-06).

Run with `uv run pytest -m integration` after
`scripts/fetch-kiwix.ps1` and `docker compose up -d --wait`.
"""

import json
import subprocess
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SERVICES = ["postgres", "valkey", "searxng", "kiwix"]
START = "start them with `docker compose up -d --wait` (see docs/getting-started-windows.md)"


def _compose(*args: str) -> str:
    result = subprocess.run(
        ["docker", "compose", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"docker compose {' '.join(args)} failed:\n{result.stderr}"
    return result.stdout


def _health() -> dict[str, str]:
    output = _compose("ps", "--all", "--format", "json").strip()
    # One JSON object per line (recent Compose) or a single JSON array (older versions).
    rows = (
        json.loads(output)
        if output.startswith("[")
        else [json.loads(line) for line in output.splitlines() if line.strip()]
    )
    return {row["Service"]: row.get("Health") or row.get("State", "") for row in rows}


@pytest.fixture(scope="module", autouse=True)
def services_running() -> None:
    try:
        health = _health()
    except FileNotFoundError:
        pytest.fail(f"Docker is not installed or not on PATH; {START}")
    missing = [name for name in SERVICES if name not in health]
    if missing:
        pytest.fail(f"not running: {', '.join(missing)}; {START}")


def test_all_four_services_are_healthy() -> None:
    assert {name: _health()[name] for name in SERVICES} == dict.fromkeys(SERVICES, "healthy")


def test_postgres_has_pgvector() -> None:
    # Inside a rolled-back transaction: proves the extension works without changing the database.
    sql = "BEGIN; CREATE EXTENSION IF NOT EXISTS vector; SELECT '[1,2,3]'::vector; ROLLBACK;"
    output = _compose(
        "exec", "-T", "postgres", "psql", "-U", "jarvis", "-d", "jarvis", "-tAq", "-c", sql
    )
    assert "[1,2,3]" in output


def test_valkey_answers_ping() -> None:
    assert _compose("exec", "-T", "valkey", "valkey-cli", "ping").strip() == "PONG"


def test_searxng_answers_a_json_search_on_localhost() -> None:
    response = httpx.get(
        "http://127.0.0.1:8888/search", params={"q": "Jarvis", "format": "json"}, timeout=30
    )
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "Jarvis"
    assert isinstance(body["results"], list)


def test_kiwix_serves_at_least_one_book() -> None:
    response = httpx.get("http://127.0.0.1:8889/catalog/v2/entries", timeout=30)
    assert response.status_code == 200
    assert "<entry>" in response.text
