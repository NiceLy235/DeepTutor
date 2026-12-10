"""Tests for sync configuration and machine identity."""

from __future__ import annotations

import json
import stat

from deeptutor.services.sync import config as sync_config


def test_round_trip(runtime_paths):
    cfg = sync_config.SyncConfig(
        remote_url="https://example.com/memories.git",
        branch="deeptutor-sync",
        initialized_at="2026-12-10T00:00:00+00:00",
        deeptutor_version="1.7.5",
    )
    sync_config.save_sync_config(runtime_paths, cfg)

    loaded = sync_config.load_sync_config(runtime_paths)
    assert loaded == cfg

    payload = json.loads(sync_config.config_path(runtime_paths).read_text(encoding="utf-8"))
    assert payload["version"] == sync_config.SYNC_CONFIG_VERSION
    assert payload["remote_url"] == "https://example.com/memories.git"


def test_last_push_and_pull_round_trip(runtime_paths):
    cfg = sync_config.SyncConfig(remote_url="https://example.com/memories.git")
    cfg.last_push = {"snapshot_id": "s1", "commit": "abc", "at": "t", "files": 2, "bytes": 10}
    cfg.last_pull = {
        "snapshot_id": "s2",
        "commit": "def",
        "machine_id": "other",
        "at": "t2",
        "files": {"a": "1", "b": "2"},
    }
    sync_config.save_sync_config(runtime_paths, cfg)
    loaded = sync_config.load_sync_config(runtime_paths)
    assert loaded is not None
    assert loaded.last_push == cfg.last_push
    assert loaded.last_pull == cfg.last_pull


def test_load_returns_none_when_missing(runtime_paths):
    assert sync_config.load_sync_config(runtime_paths) is None


def test_load_rejects_future_version(runtime_paths):
    path = sync_config.config_path(runtime_paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 99, "remote_url": "x"}), encoding="utf-8"
    )
    try:
        sync_config.load_sync_config(runtime_paths)
    except sync_config.SyncError as exc:
        assert "version" in str(exc)
    else:
        raise AssertionError("expected SyncError")


def test_load_rejects_invalid_json(runtime_paths):
    path = sync_config.config_path(runtime_paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not json", encoding="utf-8")
    try:
        sync_config.load_sync_config(runtime_paths)
    except sync_config.SyncError:
        pass
    else:
        raise AssertionError("expected SyncError")


def test_machine_id_is_stable_and_private(runtime_paths):
    first = sync_config.machine_id(runtime_paths)
    second = sync_config.machine_id(runtime_paths)
    assert first == second
    assert len(first) == 32
    path = sync_config.sync_dir(runtime_paths) / "machine_id"
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600
    # The stored value is exactly what was returned.
    assert path.read_text(encoding="utf-8").strip() == first


def test_machine_ids_differ_between_homes(runtime_paths, tmp_path):
    from deeptutor.services.path_service import PathService

    other_home = tmp_path / "other-home"
    (other_home / "data").mkdir(parents=True)
    other_paths = PathService(workspace_root=other_home / "data")
    assert sync_config.machine_id(runtime_paths) != sync_config.machine_id(other_paths)


def test_sync_dir_and_config_path(runtime_paths):
    assert sync_config.sync_dir(runtime_paths) == runtime_paths.workspace_root / ".sync"
    assert sync_config.config_path(runtime_paths) == runtime_paths.get_settings_file(
        "sync.json"
    )


def test_package_exports_lazily():
    # Importing the package must not import git or service wiring eagerly.
    import subprocess
    import sys

    script = (
        "import deeptutor.services.sync as pkg, sys; "
        "assert 'deeptutor.services.sync.service' not in sys.modules; "
        "assert pkg.SyncError is not None"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == 0, completed.stderr
