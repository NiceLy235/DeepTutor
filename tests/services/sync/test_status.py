"""Tests for sync status and drift reporting."""

from __future__ import annotations

import json

import pytest

from deeptutor.services.sync.config import sync_dir
from deeptutor.services.sync.service import SyncService


@pytest.fixture(autouse=True)
def no_real_backend_probe(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "deeptutor.services.setup.get_backend_port", lambda *args, **kwargs: 1
    )


@pytest.fixture
def service(runtime_paths, seed_learning, remote_url) -> SyncService:
    service = SyncService(runtime_paths)
    service.init(remote_url, "deeptutor-sync")
    return service


def test_status_before_init(runtime_paths) -> None:
    service = SyncService(runtime_paths)
    snapshot = service.status()
    assert snapshot.initialized is False
    assert snapshot.remote_url is None
    assert snapshot.machine_id is None  # status never creates the file
    assert not (sync_dir(runtime_paths) / "machine_id").exists()


def test_status_after_init_and_push(service) -> None:
    push = service.push()
    snapshot = service.status()
    assert snapshot.initialized is True
    assert snapshot.staging_ready is True
    assert snapshot.remote_head == push.commit
    assert snapshot.last_push["snapshot_id"] == push.snapshot_id
    assert snapshot.last_pull is None
    assert snapshot.local_files == push.files
    # The machine's own push is a baseline: local state matches it.
    assert snapshot.drift == "in sync"


def test_status_offline_skips_remote(service) -> None:
    service.push()
    snapshot = service.status(offline=True)
    assert snapshot.remote_head is None
    assert snapshot.remote_error is None


def test_status_reports_remote_error(service, runtime_paths) -> None:
    service.push()
    # Break the remote URL; status must report, not crash.
    from deeptutor.services.sync.config import SyncConfig, load_sync_config, save_sync_config

    config = load_sync_config(runtime_paths)
    assert config is not None
    config.remote_url = str(sync_dir(runtime_paths) / "gone.git")
    save_sync_config(runtime_paths, config)
    from deeptutor.services.sync.staging import configure_repo

    configure_repo(sync_dir(runtime_paths) / "repo", config, service.runner)

    snapshot = service.status()
    assert snapshot.remote_error is not None


def test_status_in_sync_and_drift(service) -> None:
    service.push()
    service.pull()  # own snapshot: establishes baseline
    assert service.status().drift == "in sync"

    journal = service.paths.workspace_root / "learning_journal/journal.json"
    journal.write_text(json.dumps({"version": 1, "entries": []}), encoding="utf-8")
    snapshot = service.status()
    assert snapshot.drift == "1 file(s) changed locally"
    assert snapshot.changed_files == ["learning_journal/journal.json"]
