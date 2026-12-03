"""Repository tooling expected by ticket M0-01 (pre-commit hooks, CI jobs, ignored files)."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_yaml(relative_path: str) -> Any:
    return yaml.safe_load((ROOT / relative_path).read_text(encoding="utf-8"))


def test_pre_commit_runs_ruff_check_and_format() -> None:
    config = _load_yaml(".pre-commit-config.yaml")
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}

    assert {"ruff-check", "ruff-format"} <= hooks.keys()
    # Hooks go through uv so the ruff version comes from uv.lock, like in CI.
    assert hooks["ruff-check"]["entry"].startswith("uv run ruff check")
    assert hooks["ruff-format"]["entry"].startswith("uv run ruff format")


def test_ci_has_the_jobs_required_by_branch_protection() -> None:
    # Branch protection on `main` requires these job names; renaming one blocks every PR.
    jobs = _load_yaml(".github/workflows/ci.yml")["jobs"]

    assert jobs["checks"]["runs-on"] == "ubuntu-latest"
    assert jobs["tests-windows"]["runs-on"] == "windows-latest"
    windows_steps = [step.get("run", "") for step in jobs["tests-windows"]["steps"]]
    assert "uv run pytest" in windows_steps


def test_gitignore_excludes_secrets_and_local_files() -> None:
    ignored = set((ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())

    assert {".env", "data/", ".claude/settings.local.json"} <= ignored
