"""Tests for the git subprocess backend and error classification."""

from __future__ import annotations

import subprocess

import pytest

from deeptutor.services.sync.git_backend import (
    GIT_BIN_ENV,
    GitError,
    GitRunner,
    _classify,
    find_git,
)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("fatal: Authentication failed for 'https://…'", "auth"),
        ("fatal: could not read Username for 'https://…': terminal prompts disabled", "auth"),
        ("git@github.com: Permission denied (publickey).", "auth"),
        ("remote: Invalid username or password.", "auth"),
        ("remote: Repository not found.\nfatal: could not read Username", "auth"),
        ("fatal: unable to access '…': Could not resolve host: github.com", "network"),
        ("fatal: unable to access '…': Failed to connect to … port 443", "network"),
        ("fatal: repository https://…/x.git/ not found", "not_found"),
        ("fatal: 'repo' does not appear to be a git repository", "not_found"),
        ("error: src refspec main does not match any", "other"),
        (
            " ! [rejected]        deeptutor-sync -> deeptutor-sync (non-fast-forward)",
            "non_fast_forward",
        ),
        ("hint: Updates were rejected because the tip of your current branch is behind", "other"),
        ("merge: unrelated histories", "other"),
        ("", "other"),
    ],
)
def test_classification_table(output: str, expected: str) -> None:
    assert _classify(output) == expected, output


def test_find_git_uses_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GIT_BIN_ENV, "/opt/special/git")
    assert find_git() == "/opt/special/git"


def test_find_git_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GIT_BIN_ENV, raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    try:
        find_git()
    except GitError as exc:
        assert exc.kind == "missing"
    else:
        raise AssertionError("expected GitError")


def test_runner_executes_git_without_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner = GitRunner(git_bin="/usr/bin/git", timeout=5)
    completed = runner.run(["--version"], cwd="/tmp")

    assert completed.stdout == "ok\n"
    argv = captured["argv"]
    assert isinstance(argv, list)
    assert argv == ["/usr/bin/git", "--version"]
    kwargs = captured["kwargs"]
    assert kwargs.get("shell") is None or kwargs.get("shell") is False
    assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert kwargs["timeout"] == 5


def test_runner_rejects_non_list_args() -> None:
    runner = GitRunner(git_bin="/usr/bin/git")
    try:
        runner.run("git push")  # type: ignore[arg-type]
    except GitError as exc:
        assert exc.kind == "other"
    else:
        raise AssertionError("expected GitError")


def test_runner_missing_binary() -> None:
    runner = GitRunner(git_bin="/nonexistent/git-xyz")
    try:
        runner.run(["--version"])
    except GitError as exc:
        assert exc.kind == "missing"
    else:
        raise AssertionError("expected GitError")


def test_runner_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner = GitRunner(git_bin="/usr/bin/git", timeout=1)
    try:
        runner.run(["fetch"])
    except GitError as exc:
        assert exc.kind == "timeout"
    else:
        raise AssertionError("expected GitError")


def test_runner_check_false_returns_failed_process(tmp_path) -> None:
    runner = GitRunner()
    completed = runner.run(["-C", str(tmp_path), "rev-parse", "--verify", "nope"], check=False)
    assert completed.returncode != 0


def test_runner_success_against_real_repo(bare_remote) -> None:
    runner = GitRunner()
    completed = runner.run(["ls-remote", str(bare_remote)])
    assert "refs/heads/main" in completed.stdout
