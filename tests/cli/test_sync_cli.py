"""CLI tests for ``deeptutor sync init/push`` (pull/status covered later)."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest
from typer.testing import CliRunner

from deeptutor_cli.main import app

runner = CliRunner()

BRANCH = "deeptutor-sync"


def run_git(*args: str | Path, cwd: Path | None = None) -> str:
    completed = subprocess.run(
        ["git", *[str(a) for a in args]],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    root = tmp_path / "cli-home"
    (root / "data").mkdir(parents=True)
    return root


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    bare = tmp_path / "cli-remote.git"
    run_git("init", "--bare", "-b", "main", bare)
    return bare


@pytest.fixture(autouse=True)
def no_real_backend_probe(monkeypatch: pytest.MonkeyPatch):
    """Keep the health probe off the developer's real backend.

    A live backend on the machine's configured port would make every pull
    refuse; tests that want a "running backend" fake it explicitly.
    """

    monkeypatch.setattr(
        "deeptutor.services.setup.get_backend_port", lambda *args, **kwargs: 1
    )


def _invoke(home: Path, *args: str):
    return runner.invoke(app, ["sync", *args, "--home", str(home)])


def test_init_and_push_round_trip(home: Path, remote: Path) -> None:
    result = _invoke(home, "init", "--repo", str(remote))
    assert result.exit_code == 0, result.output
    assert "Initialized sync" in result.output

    # Seed minimal learning data, then push.
    journal = home / "data/learning_journal/journal.json"
    journal.parent.mkdir(parents=True)
    journal.write_text("{}", encoding="utf-8")

    result = _invoke(home, "push")
    assert result.exit_code == 0, result.output
    assert "Pushed snapshot" in result.output

    refs = run_git("ls-remote", remote)
    assert f"refs/heads/{BRANCH}" in refs


def test_push_without_init_exits_1(home: Path) -> None:
    result = _invoke(home, "push")
    assert result.exit_code == 1
    assert "sync push failed" in result.output
    assert "not configured" in result.output
    assert "Traceback" not in result.output


def test_init_bad_repo_exits_1(home: Path, tmp_path: Path) -> None:
    result = _invoke(home, "init", "--repo", str(tmp_path / "missing.git"))
    assert result.exit_code == 1
    assert "sync init failed" in result.output
    assert "Traceback" not in result.output


def test_init_refuses_main_branch(home: Path, remote: Path) -> None:
    result = _invoke(home, "init", "--repo", str(remote), "--branch", "main")
    assert result.exit_code == 1
    assert "Refusing" in result.output


def test_home_option_selects_data_root(home: Path, remote: Path, tmp_path: Path) -> None:
    other = tmp_path / "other-home"
    (other / "data").mkdir(parents=True)
    result = runner.invoke(app, ["sync", "init", "--repo", str(remote), "--home", str(other)])
    assert result.exit_code == 0, result.output
    assert (other / "data/user/settings/sync.json").is_file()
    assert not (home / "data/user/settings/sync.json").exists()


def test_git_failure_surfaces_kind_not_traceback(home: Path, tmp_path: Path) -> None:
    result = _invoke(home, "init", "--repo", str(tmp_path / "missing.git"))
    assert result.exit_code == 1
    assert "Traceback" not in result.output


def test_cli_only_install_home_help_stays_fast() -> None:
    result = runner.invoke(app, ["sync", "--help"])
    assert result.exit_code == 0
    for command in ("init", "push", "pull", "status"):
        assert command in result.output


def test_pull_list_and_pull_round_trip(home: Path, remote: Path, tmp_path: Path) -> None:
    # Machine A (home) pushes; machine B (other home) lists and pulls.
    journal = home / "data/learning_journal/journal.json"
    journal.parent.mkdir(parents=True)
    journal.write_text("{}", encoding="utf-8")
    assert _invoke(home, "init", "--repo", str(remote)).exit_code == 0
    assert _invoke(home, "push").exit_code == 0

    other = tmp_path / "second-home"
    (other / "data").mkdir(parents=True)
    result = runner.invoke(
        app, ["sync", "init", "--repo", str(remote), "--home", str(other)]
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["sync", "pull", "--list", "--home", str(other)])
    assert result.exit_code == 0, result.output
    assert "Remote snapshots" in result.output

    result = runner.invoke(app, ["sync", "pull", "--home", str(other)])
    assert result.exit_code == 0, result.output
    assert "Restored snapshot" in result.output
    assert (other / "data/learning_journal/journal.json").is_file()


def test_pull_dry_run_writes_nothing(home: Path, remote: Path, tmp_path: Path) -> None:
    assert _invoke(home, "init", "--repo", str(remote)).exit_code == 0
    assert _invoke(home, "push").exit_code == 0
    other = tmp_path / "dry-home"
    (other / "data").mkdir(parents=True)
    runner.invoke(app, ["sync", "init", "--repo", str(remote), "--home", str(other)])

    result = runner.invoke(app, ["sync", "pull", "--dry-run", "--home", str(other)])
    assert result.exit_code == 0, result.output
    assert "Would restore" in result.output
    assert not (other / "data/learning_journal").exists()


def test_pull_bad_snapshot_exits_1(home: Path, remote: Path) -> None:
    assert _invoke(home, "init", "--repo", str(remote)).exit_code == 0
    assert _invoke(home, "push").exit_code == 0
    result = _invoke(home, "pull", "--snapshot", "20990101-000000-zzzzzzzz")
    assert result.exit_code == 1
    assert "not found" in result.output
    assert "Traceback" not in result.output


def test_pull_backend_running_confirm_declined(
    home: Path, remote: Path, monkeypatch
) -> None:
    assert _invoke(home, "init", "--repo", str(remote)).exit_code == 0
    assert _invoke(home, "push").exit_code == 0

    from deeptutor.services.sync.service import BackendStatus

    monkeypatch.setattr(
        "deeptutor.services.sync.service.SyncService.detect_running_backend",
        lambda self: BackendStatus(running=True, detail="launcher pid 1"),
    )
    result = runner.invoke(app, ["sync", "pull", "--home", str(home)], input="n\n")
    assert result.exit_code == 1
    assert "Refusing to pull" in result.output

    result = runner.invoke(app, ["sync", "pull", "--home", str(home)], input="y\n")
    assert result.exit_code == 0, result.output
    assert "Restored snapshot" in result.output


def test_status_command(home: Path, remote: Path) -> None:
    result = _invoke(home, "status")
    assert result.exit_code == 0
    assert "not configured" in result.output

    assert _invoke(home, "init", "--repo", str(remote)).exit_code == 0
    journal = home / "data/learning_journal/journal.json"
    journal.parent.mkdir(parents=True)
    journal.write_text("{}", encoding="utf-8")
    assert _invoke(home, "push").exit_code == 0

    result = _invoke(home, "status")
    assert result.exit_code == 0, result.output
    assert "Remote:" in result.output
    assert "Last push:" in result.output
    assert "in sync" in result.output

    result = _invoke(home, "status", "--offline")
    assert result.exit_code == 0
    assert "skipped" in result.output
