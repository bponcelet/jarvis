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

    assert jobs.keys() == {"checks", "tests-windows", "licenses", "audit", "integration"}
    assert jobs["checks"]["runs-on"] == "ubuntu-latest"
    assert jobs["tests-windows"]["runs-on"] == "windows-latest"

    def runs(job: str) -> str:
        return "\n".join(step.get("run", "") for step in jobs[job]["steps"])

    assert "uv run pytest" in runs("tests-windows")
    assert "jarvis.devtools.licenses" in runs("licenses")
    assert "pip-audit" in runs("audit")
    assert "docker compose up -d --wait" in runs("integration")
    assert "pytest -m integration" in runs("integration")


def test_ci_uses_current_actions_and_the_lock_file() -> None:
    workflow = _load_yaml(".github/workflows/ci.yml")
    steps = [step for job in workflow["jobs"].values() for step in job["steps"]]
    uses = [step["uses"] for step in steps if "uses" in step]

    # Node 20 actions are deprecated on GitHub runners.
    assert all(not u.startswith(("actions/checkout@v4", "astral-sh/setup-uv@v5")) for u in uses)
    # A stale uv.lock must fail CI instead of being silently re-resolved.
    syncs = [step["run"] for step in steps if step.get("run", "").startswith("uv sync")]
    assert syncs and all("--locked" in s for s in syncs)
    # Third-party packages run in CI: the token stays read-only.
    assert workflow["permissions"] == {"contents": "read"}


def test_gitignore_excludes_secrets_and_local_files() -> None:
    ignored = set((ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())

    assert {".env", "data/", ".claude/settings.local.json"} <= ignored
