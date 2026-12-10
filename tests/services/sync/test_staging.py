"""Integration tests for the staging clone (real git, local remotes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from deeptutor.services.sync.config import SyncConfig
from deeptutor.services.sync.git_backend import GitError, GitRunner
from deeptutor.services.sync.staging import (
    PushConflict,
    bootstrap_orphan_branch,
    commit_and_push,
    prepare_staging,
    refresh_mirror,
    remote_head,
    staging_paths,
)

from .conftest import run_git

BRANCH = "deeptutor-sync"


@pytest.fixture
def runner() -> GitRunner:
    return GitRunner()


@pytest.fixture
def config(remote_url: str) -> SyncConfig:
    return SyncConfig(remote_url=remote_url, branch=BRANCH)


@pytest.fixture
def staging(runtime_paths, config: SyncConfig, runner: GitRunner) -> Path:
    return prepare_staging(runtime_paths, config, runner)


def _remote_head_sha(remote: Path) -> str:
    return run_git("ls-remote", remote, "refs/heads/main").split()[0]


def _external_commit(remote: Path, tmp_path: Path, name: str, content: str) -> None:
    """Push a commit to the remote sync branch from an unrelated clone."""

    work = tmp_path / f"external-{name}"
    work.mkdir()
    run_git("init", "-b", "main", cwd=work)
    run_git("fetch", str(remote), f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}", cwd=work)
    run_git("checkout", "-B", BRANCH, f"refs/remotes/origin/{BRANCH}", cwd=work)
    target = work / "deeptutor/snapshots/external.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    run_git("add", "-A", cwd=work)
    run_git(
        "-c",
        "user.name=external",
        "-c",
        "user.email=external@example.com",
        "commit",
        "-m",
        f"external {name}",
        cwd=work,
    )
    run_git("push", str(remote), f"refs/heads/{BRANCH}:refs/heads/{BRANCH}", cwd=work)


def test_prepare_creates_repo_with_narrow_config(runtime_paths, config, runner) -> None:
    repo = prepare_staging(runtime_paths, config, runner)
    assert (repo / ".git").is_dir()
    assert (repo / ".gitattributes").read_text(encoding="utf-8") == "* -text\n"

    def cfg(key: str) -> str:
        return runner.run(["-C", str(repo), "config", "--get", key]).stdout.strip()

    assert cfg("remote.origin.url") == config.remote_url
    assert cfg("remote.origin.fetch") == (f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    assert cfg("remote.origin.push") == f"refs/heads/{BRANCH}:refs/heads/{BRANCH}"
    assert cfg("user.name") == "deeptutor-sync"
    assert cfg("core.autocrlf") == "false"
    assert cfg("commit.gpgsign") == "false"


def test_prepare_is_idempotent(runtime_paths, config, runner) -> None:
    prepare_staging(runtime_paths, config, runner)
    prepare_staging(runtime_paths, config, runner)
    # Reconfiguration survives a remote URL change.
    changed = SyncConfig(remote_url=config.remote_url + "-moved", branch=BRANCH)
    repo = prepare_staging(runtime_paths, changed, runner)
    url = runner.run(["-C", str(repo), "config", "--get", "remote.origin.url"])
    assert url.stdout.strip().endswith("-moved")


def test_bootstrap_creates_orphan_branch_without_touching_main(
    runtime_paths, config, runner, staging, bare_remote
) -> None:
    main_before = _remote_head_sha(bare_remote)
    assert bootstrap_orphan_branch(staging, runner, BRANCH) is True

    refs = run_git("ls-remote", bare_remote)
    assert f"refs/heads/{BRANCH}" in refs
    assert _remote_head_sha(bare_remote) == main_before

    # The bootstrap commit has no parent: a true orphan root.
    log = run_git("-C", str(staging), "log", "--format=%P", f"refs/heads/{BRANCH}")
    assert log == ""


def test_bootstrap_on_existing_branch_returns_false(
    runtime_paths, config, runner, staging, tmp_path, bare_remote
) -> None:
    bootstrap_orphan_branch(staging, runner, BRANCH)
    # Advance the remote branch so this machine's fresh orphan commit is no
    # longer identical/fast-forwardable — the real "lost the race" shape.
    _external_commit(bare_remote, tmp_path, "winner", "theirs\n")
    assert bootstrap_orphan_branch(staging, runner, BRANCH) is False


def test_bootstrap_on_empty_remote(runtime_paths, empty_remote, runner) -> None:
    config = SyncConfig(remote_url=str(empty_remote), branch=BRANCH)
    repo = prepare_staging(runtime_paths, config, runner)
    assert bootstrap_orphan_branch(repo, runner, BRANCH) is True
    assert remote_head(repo, runner, BRANCH) is not None


def test_refresh_returns_none_when_branch_missing(runtime_paths, config, runner, staging) -> None:
    assert refresh_mirror(staging, runner, BRANCH) is None


def test_refresh_hard_resets_worktree(
    runtime_paths, config, runner, staging, tmp_path, bare_remote
) -> None:
    bootstrap_orphan_branch(staging, runner, BRANCH)
    _external_commit(bare_remote, tmp_path, "one", "first\n")
    sha = refresh_mirror(staging, runner, BRANCH)
    assert sha == remote_head(staging, runner, BRANCH)
    assert (staging / "deeptutor/snapshots/external.txt").read_text(encoding="utf-8") == "first\n"

    # Local modifications and untracked leftovers are wiped by refresh.
    (staging / "deeptutor/snapshots/external.txt").write_text("dirty", encoding="utf-8")
    leftover = staging / "deeptutor/snapshots/stray.txt"
    leftover.write_text("stray", encoding="utf-8")
    _external_commit(bare_remote, tmp_path, "two", "second\n")
    refresh_mirror(staging, runner, BRANCH)
    assert (staging / "deeptutor/snapshots/external.txt").read_text(encoding="utf-8") == "second\n"
    assert not leftover.exists()


def test_refresh_raises_on_unreachable_remote(
    runtime_paths, config, runner, staging, monkeypatch
) -> None:
    broken = SyncConfig(
        remote_url=str(staging_paths(runtime_paths).root / "not-a-repo"), branch=BRANCH
    )
    from deeptutor.services.sync.staging import configure_repo

    configure_repo(staging, broken, runner)
    with pytest.raises(GitError):
        refresh_mirror(staging, runner, BRANCH)


def test_commit_and_push_publishes_snapshot_tree(
    runtime_paths, config, runner, staging, bare_remote
) -> None:
    bootstrap_orphan_branch(staging, runner, BRANCH)
    refresh_mirror(staging, runner, BRANCH)
    target = staging / "deeptutor/snapshots/20261210-120000-aaaa/resource.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")

    commit = commit_and_push(staging, runner, BRANCH, "snapshot 20261210-120000-aaaa")

    assert commit == remote_head(staging, runner, BRANCH)
    listing = run_git("-C", str(staging), "ls-files")
    assert ".gitattributes" in listing
    assert "deeptutor/snapshots/20261210-120000-aaaa/resource.json" in listing


def test_commit_and_push_nothing_to_commit_returns_head(
    runtime_paths, config, runner, staging, bare_remote
) -> None:
    bootstrap_orphan_branch(staging, runner, BRANCH)
    refresh_mirror(staging, runner, BRANCH)
    first = commit_and_push(staging, runner, BRANCH, "empty")
    second = commit_and_push(staging, runner, BRANCH, "empty again")
    assert first == second


def test_commit_and_push_rebases_over_concurrent_push(
    runtime_paths, config, runner, staging, tmp_path, bare_remote
) -> None:
    bootstrap_orphan_branch(staging, runner, BRANCH)
    refresh_mirror(staging, runner, BRANCH)
    _external_commit(bare_remote, tmp_path, "concurrent", "theirs\n")

    target = staging / "deeptutor/snapshots/20261210-120000-aaaa/ours.txt"
    target.parent.mkdir(parents=True)
    target.write_text("ours\n", encoding="utf-8")
    commit = commit_and_push(staging, runner, BRANCH, "snapshot ours")

    # Both changes now live on the remote branch, ours on top.
    files = run_git(
        "-C", str(staging), "ls-tree", "-r", "--name-only", f"refs/remotes/origin/{BRANCH}"
    ).splitlines()
    assert "deeptutor/snapshots/external.txt" in files
    assert "deeptutor/snapshots/20261210-120000-aaaa/ours.txt" in files
    assert commit == remote_head(staging, runner, BRANCH)


def test_commit_and_push_conflict_raises_with_local_commit(
    runtime_paths, config, runner, staging, tmp_path, bare_remote
) -> None:
    bootstrap_orphan_branch(staging, runner, BRANCH)
    refresh_mirror(staging, runner, BRANCH)
    # Both sides write the same path with different bytes: rebase cannot merge.
    _external_commit(bare_remote, tmp_path, "conflicting", "theirs\n")
    contested = staging / "deeptutor/snapshots/external.txt"
    contested.parent.mkdir(parents=True, exist_ok=True)
    contested.write_text("ours\n", encoding="utf-8")

    with pytest.raises(PushConflict) as excinfo:
        commit_and_push(staging, runner, BRANCH, "snapshot conflicting")
    assert excinfo.value.commit
    # The local commit survives, untouched by the aborted rebase.
    assert run_git("-C", str(staging), "cat-file", "-e", excinfo.value.commit) == ""
    # Remote keeps the external commit only.
    assert remote_head(staging, runner, BRANCH) != excinfo.value.commit


def test_operations_never_touch_main(
    runtime_paths, config, runner, staging, tmp_path, bare_remote
) -> None:
    main_before = _remote_head_sha(bare_remote)
    bootstrap_orphan_branch(staging, runner, BRANCH)
    refresh_mirror(staging, runner, BRANCH)
    target = staging / "deeptutor/snapshots/20261210-120000-aaaa/x.txt"
    target.parent.mkdir(parents=True)
    target.write_text("x", encoding="utf-8")
    commit_and_push(staging, runner, BRANCH, "snapshot")
    _external_commit(bare_remote, tmp_path, "more", "more\n")
    refresh_mirror(staging, runner, BRANCH)

    refs = run_git("ls-remote", bare_remote)
    main_line = next(line for line in refs.splitlines() if line.endswith("refs/heads/main"))
    assert main_line.split()[0] == main_before
    # The staging clone never materialized main either.
    branches = run_git("-C", str(staging), "branch", "--format=%(refname:short)").splitlines()
    assert branches == [BRANCH]


def test_remote_head_missing_branch_returns_none(runtime_paths, config, runner, staging) -> None:
    assert remote_head(staging, runner, BRANCH) is None
