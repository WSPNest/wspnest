"""Tests for pyproject.toml and the streamlined 4-command wspnest CLI."""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wspnest", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_pyproject_declares_wspnest_console_script():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "wspnest"
    assert data["project"]["scripts"]["wspnest"] == "wspnest.__main__:main"


def test_cli_help_shows_primary_commands_and_hides_legacy_aliases():
    res = _run_cli("--help")
    assert res.returncode == 0
    for cmd in ("lint", "nop", "oracle", "baselines", "build", "run"):
        assert cmd in res.stdout
    assert "==SUPPRESS==" not in res.stdout
    assert "train-data" not in res.stdout
    # Separate nop and oracle help menus parse cleanly
    assert _run_cli("nop", "--help").returncode == 0
    assert _run_cli("oracle", "--help").returncode == 0
    assert _run_cli("check", "--help").returncode == 0
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "uv run wspnest nop" in readme and "uv run wspnest oracle" in readme
    assert "uv run wspnest run" in readme
    assert "maintainer-trials" in readme


def test_cli_lint_and_baselines_work_on_repo():
    res_lint = _run_cli("lint", "--no-tests")
    assert res_lint.returncode == 0
    assert "[PASS] validate" in res_lint.stdout

    res_base = _run_cli("baselines", "wsp-gym")
    assert res_base.returncode == 0
    assert "x_floor=" in res_base.stdout and "x_ref=" in res_base.stdout


def test_cli_backwards_compatible_validate_alias():
    res = _run_cli("validate")
    assert res.returncode == 0 and "ok" in res.stdout
