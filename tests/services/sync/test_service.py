"""Service-level tests for init and push."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from deeptutor.services.sync import SyncError, SyncNotInitialized, SyncService
from deeptutor.services.sync.config import load_sync_config, machine_id, sync_dir
from deeptutor.services.sync.snapshot import list_snapshots

from .conftest import run_git, write_mastery_db

BRANCH = "deeptutor-sync"


@pytest.fixture
def service(runtime_paths) -> SyncService:
    return SyncService(runtime_paths)


def _remote(remote: Path) -> Path:
    return remote


def test_push_requires_init(service) -> None:
    with pytest.raises(SyncNotInitialized):
        service.push()


def test_init_validates_inputs(service) -> None:
    for repo, branch in (
        ("", "b"),
        ("   ", "b"),
        ("https://x.git", ""),
        ("https://x.git", "main"),
        ("https://x.git", "a/b"),
    ):
        with pytest.raises(SyncError):
            service.init(repo, branch)
    # Nothing was recorded.
    assert load_sync_config(service.paths) is None


def test_init_records_config_and_bootstraps(service, remote_url, bare_remote) -> None:
    result = service.init(remote_url, BRANCH)

    assert result.bootstrapped is True
    config = load_sync_config(service.paths)
    assert config is not None
    assert config.remote_url == remote_url
    assert config.branch == BRANCH
    assert config.initialized_at
    assert config.deeptutor_version
    refs = run_git("ls-remote", bare_remote)
    assert f"refs/heads/{BRANCH}" in refs


def test_init_again_after_branch_exists(service, remote_url) -> None:
    service.init(remote_url, BRANCH)
    result = service.init(remote_url, BRANCH)
    assert result.bootstrapped is False


def test_init_on_empty_remote(service, empty_remote) -> None:
    service.init(str(empty_remote), BRANCH)
    assert run_git("ls-remote", empty_remote).strip() != ""


def test_init_unreachable_remote_leaves_no_config(service, tmp_path) -> None:
    with pytest.raises(SyncError):
        service.init(str(tmp_path / "not-a-repo"), BRANCH)
    assert load_sync_config(service.paths) is None
    assert sync_dir(service.paths).exists()  # staging scaffolding may exist


def test_init_does_not_touch_main(service, remote_url, bare_remote) -> None:
    main_before = run_git("ls-remote", bare_remote, "refs/heads/main").split()[0]
    service.init(remote_url, BRANCH)
    service.push()
    main_after = run_git("ls-remote", bare_remote, "refs/heads/main").split()[0]
    assert main_before == main_after


def test_push_writes_snapshot_tree_and_manifest(
    service, runtime_paths, seed_learning, remote_url, bare_remote
) -> None:
    service.init(remote_url, BRANCH)
    result = service.push()

    assert result.files == 12
    assert result.snapshot_id.endswith(machine_id(runtime_paths)[:8])
    repo = sync_dir(runtime_paths) / "repo"
    manifest_path = repo / "deeptutor" / "snapshots" / result.snapshot_id / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relpaths = {entry["relpath"] for entry in manifest["files"]}
    assert "learning_journal/journal.json" in relpaths
    assert "user/workspace/learning/mastery/mastery.sqlite3" in relpaths
    assert "user/workspace/reading/_catalog.sqlite3" in relpaths
    assert "memory/trace/session.jsonl" in relpaths

    # The pushed tree is on the remote, secrets are not.
    remote_tree = run_git(
        "-C", str(repo), "ls-tree", "-r", "--name-only", f"refs/remotes/origin/{BRANCH}"
    ).splitlines()
    assert any("mastery.sqlite3" in line for line in remote_tree)
    assert not any(
        fragment in line
        for line in remote_tree
        for fragment in ("auth.json", "model_catalog", "integrations.json", "chat_history")
    )

    # last_push recorded.
    config = load_sync_config(runtime_paths)
    assert config.last_push["snapshot_id"] == result.snapshot_id
    assert config.last_push["commit"] == result.commit
    assert config.last_push["files"] == result.files


def test_push_snapshot_sqlite_is_self_contained(
    service, runtime_paths, seed_learning, remote_url
) -> None:
    """The snapshot's mastery db answers queries with no sidecars, even when
    the live database still has rows only in its WAL."""

    live = runtime_paths.workspace_root / "user/workspace/learning/mastery/mastery.sqlite3"
    keeper = sqlite3.connect(live)  # holds the WAL open, like a backend would
    writer = sqlite3.connect(live)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE IF NOT EXISTS late_rows (id INTEGER PRIMARY KEY, v TEXT)")
    writer.execute("INSERT INTO late_rows (v) VALUES ('wal-only')")
    writer.commit()

    service.init(remote_url, BRANCH)
    result = service.push()

    snap = (
        sync_dir(runtime_paths)
        / "repo/deeptutor/snapshots"
        / result.snapshot_id
        / "user/workspace/learning/mastery/mastery.sqlite3"
    )
    conn = sqlite3.connect(f"file:{snap}?mode=ro", uri=True)
    try:
        assert conn.execute("SELECT v FROM late_rows").fetchall() == [("wal-only",)]
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()
        writer.close()
        keeper.close()


def test_push_is_read_only_on_local_data(service, runtime_paths, seed_learning, remote_url) -> None:
    """Push must not modify any local learning data.

    Reading a WAL-mode database through sqlite may materialize empty
    ``-wal``/``-shm`` coordination files next to it — normal reader
    behavior, not a data change — so sidecars and sync's own bookkeeping
    file are excluded from the byte comparison.
    """

    data = runtime_paths.workspace_root

    def snapshot_tree() -> dict[str, bytes]:
        return {
            str(p.relative_to(data)): p.read_bytes()
            for p in data.rglob("*")
            if p.is_file()
            and ".sync" not in p.parts
            and p.name != "sync.json"
            and not p.name.endswith(("-wal", "-shm", "-journal"))
        }

    service.init(remote_url, BRANCH)  # config write happens here, not in push
    before = snapshot_tree()
    service.push()
    assert snapshot_tree() == before


def test_push_prunes_only_own_snapshots(
    service, runtime_paths, seed_learning, remote_url, bare_remote, tmp_path, monkeypatch
) -> None:
    service.init(remote_url, BRANCH)

    # Another machine pushes its snapshot from its own clone.
    other = tmp_path / "other-machine"
    other.mkdir()
    run_git("init", "-b", "main", cwd=other)
    run_git(
        "fetch", str(bare_remote), f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}", cwd=other
    )
    run_git("checkout", "-B", BRANCH, f"refs/remotes/origin/{BRANCH}", cwd=other)
    other_dir = other / "deeptutor/snapshots/20260101-000000-eeeeeeee"
    other_dir.mkdir(parents=True)
    (other_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "snapshot_id": "20260101-000000-eeeeeeee",
                "machine_id": "e" * 32,
                "created_at": "2026-01-01T00:00:00+00:00",
                "deeptutor_version": "1.7.5",
                "files": [],
            }
        ),
        encoding="utf-8",
    )
    run_git("add", "-A", cwd=other)
    run_git(
        "-c",
        "user.name=other",
        "-c",
        "user.email=other@machine",
        "commit",
        "-m",
        "other machine snapshot",
        cwd=other,
    )
    run_git("push", str(bare_remote), f"refs/heads/{BRANCH}:refs/heads/{BRANCH}", cwd=other)

    # Three pushes of ours; ids forced distinct (wall-clock ids can collide
    # within one second, which would collapse them into a single snapshot).
    snapshots = []
    for index in range(3):
        if index:
            monkeypatch.setattr(
                "deeptutor.services.sync.service.new_snapshot_id",
                lambda machine, now=None, _i=index: f"2026121{index}-120000-{machine[:8]}",
            )
        snapshots.append(service.push(prune_keep=2).snapshot_id)

    repo = sync_dir(runtime_paths) / "repo"
    remaining = [item.snapshot_id for item in list_snapshots(repo)]
    assert len(remaining) == 3  # the other machine's + our two newest
    assert "20260101-000000-eeeeeeee" in remaining
    assert snapshots[0] not in remaining
    assert snapshots[1] in remaining
    assert snapshots[2] in remaining


def test_push_without_local_data_pushes_empty_manifest(service, runtime_paths, remote_url) -> None:
    service.init(remote_url, BRANCH)
    result = service.push()
    assert result.files == 0
    summaries = list_snapshots(sync_dir(runtime_paths) / "repo")
    assert [item.snapshot_id for item in summaries] == [result.snapshot_id]
