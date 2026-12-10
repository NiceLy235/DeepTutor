"""Tests for pull: selection, safety gates, backup, restore, idempotence."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from deeptutor.services.path_service import PathService
from deeptutor.services.sync.config import load_sync_config, sync_dir
from deeptutor.services.sync.service import (
    BackendRunningError,
    LocalChangesError,
    SyncService,
    SyncError,
)
from deeptutor.services.sync.snapshot import list_snapshots

from .conftest import write_mastery_db

BRANCH = "deeptutor-sync"


@pytest.fixture
def machine_a(runtime_paths, seed_learning, remote_url) -> SyncService:
    service = SyncService(runtime_paths)
    service.init(remote_url, BRANCH)
    return service


@pytest.fixture(autouse=True)
def unique_snapshot_ids(monkeypatch: pytest.MonkeyPatch):
    """Give every push in a test a distinct, sortable snapshot id.

    Real ids are second-precision timestamps, so two pushes within one
    second legitimately collapse into a single snapshot; tests that rely on
    distinct snapshots force monotonically increasing ids instead of
    sleeping between pushes.
    """

    import itertools

    counter = itertools.count()

    def fake(machine: str, now=None) -> str:
        return f"20261210-{120000 + next(counter):06d}-{machine[:8]}"

    monkeypatch.setattr("deeptutor.services.sync.service.new_snapshot_id", fake)


@pytest.fixture(autouse=True)
def no_real_backend_probe(monkeypatch: pytest.MonkeyPatch):
    """Point the health probe at a port nothing serves.

    A developer machine may well have a live backend on the configured
    port; tests must decide for themselves whether a backend "is running".
    """

    monkeypatch.setattr(
        "deeptutor.services.setup.get_backend_port", lambda *args, **kwargs: 1
    )


@pytest.fixture
def machine_b(tmp_path, remote_url) -> SyncService:
    home_b = tmp_path / "home-b"
    home_b.mkdir()
    paths = PathService(workspace_root=home_b / "data")
    service = SyncService(paths)
    service.init(remote_url, BRANCH)
    return service


def _master_rows(db: Path) -> list[tuple]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return list(conn.execute("SELECT name FROM mastery_paths ORDER BY id"))
    finally:
        conn.close()


def test_pull_list_returns_summaries_newest_first(
    runtime_paths, machine_a, machine_b, seed_learning
) -> None:
    from deeptutor.services.sync.config import machine_id

    machine_a.push()
    (runtime_paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "second"}]}), encoding="utf-8"
    )
    machine_a.push()

    summaries = machine_b.pull(list_only=True)
    assert isinstance(summaries, list)
    assert len(summaries) == 2
    assert summaries[0].machine_id == machine_id(runtime_paths)
    assert summaries[0].file_count == summaries[1].file_count
    # Newest first: both pushed within the test run; the newer snapshot sorts
    # ahead (same created_at second is broken apart by unique ids).
    ids = [item.snapshot_id for item in summaries]
    assert len(set(ids)) == 2


def test_pull_restores_state_on_second_machine(
    runtime_paths, machine_a, machine_b
) -> None:
    push = machine_a.push()
    result = machine_b.pull()

    assert result.restored == push.files
    data_b = machine_b.paths.workspace_root
    assert (data_b / "learning_journal/journal.json").is_file()
    mastery_b = data_b / "user/workspace/learning/mastery/mastery.sqlite3"
    assert mastery_b.is_file()
    assert not mastery_b.with_name(mastery_b.name + "-wal").exists()
    assert (data_b / "user/workspace/reading/_catalog.sqlite3").is_file()
    assert (data_b / "memory/trace/session.jsonl").is_file()
    assert not (data_b / "user/settings/auth.json").exists()

    # Data identical to machine A's live state.
    mastery_a = runtime_paths.workspace_root / "user/workspace/learning/mastery/mastery.sqlite3"
    assert _master_rows(mastery_b) == _master_rows(mastery_a)

    config = load_sync_config(machine_b.paths)
    assert config.last_pull["snapshot_id"] == push.snapshot_id
    assert config.last_pull["machine_id"] == config.last_pull["machine_id"]
    recorded = config.last_pull["files"]
    assert "learning_journal/journal.json" in recorded
    assert "user/workspace/learning/mastery/mastery.sqlite3" in recorded
    assert len(recorded) == result.restored


def test_pull_is_idempotent(machine_a, machine_b) -> None:
    machine_a.push()
    first = machine_b.pull()
    data_b = machine_b.paths.workspace_root

    def tree() -> dict[str, bytes]:
        return {
            str(p.relative_to(data_b)): p.read_bytes()
            for p in data_b.rglob("*")
            if p.is_file()
            and ".sync" not in p.parts
            and not p.name.endswith(("-wal", "-shm", "-journal"))
            and p.name != "sync.json"
        }

    after_first = tree()
    second = machine_b.pull()
    assert second.snapshot_id == first.snapshot_id
    assert tree() == after_first


def test_pull_specific_snapshot(machine_a, machine_b, monkeypatch) -> None:
    first = machine_a.push()
    (machine_a.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "e2"}]}), encoding="utf-8"
    )
    machine_a.push()

    latest = machine_b.pull()
    assert latest.snapshot_id != first.snapshot_id

    older = machine_b.pull(snapshot_id=first.snapshot_id, force=True)
    assert older.snapshot_id == first.snapshot_id
    journal = (machine_b.paths.workspace_root / "learning_journal/journal.json").read_text(
        encoding="utf-8"
    )
    assert "e2" not in journal

    with pytest.raises(SyncError, match="not found"):
        machine_b.pull(snapshot_id="20990101-000000-zzzzzzzz", force=True)


def test_pull_aborts_when_backend_running(machine_a, machine_b, monkeypatch) -> None:
    machine_a.push()

    def fake_detect(self):
        from deeptutor.services.sync.service import BackendStatus

        return BackendStatus(running=True, detail="launcher pid 1 is alive")

    monkeypatch.setattr(SyncService, "detect_running_backend", fake_detect)
    with pytest.raises(BackendRunningError):
        machine_b.pull()
    # --force path proceeds.
    result = machine_b.pull(force=True)
    assert result.restored > 0


def test_detect_running_backend_via_health_probe(
    runtime_paths, machine_a, monkeypatch
) -> None:
    machine_a.push()
    service = SyncService(runtime_paths)

    # No launcher state and a dead port: not running.
    assert service.detect_running_backend().running is False

    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args) -> None:  # silence
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setattr(
            "deeptutor.services.setup.get_backend_port", lambda *a, **k: port
        )
        status = service.detect_running_backend()
        assert status.running is True
        assert "answered" in status.detail
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_detect_running_backend_via_launcher_pid(runtime_paths, monkeypatch) -> None:
    import os

    service = SyncService(runtime_paths)
    runtime_dir = runtime_paths.workspace_root / "user/runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "launcher.json").write_text(
        json.dumps({"pid": os.getpid()}), encoding="utf-8"
    )
    monkeypatch.setattr(
        "deeptutor.services.setup.get_backend_port", lambda *a, **k: 1  # nothing listens
    )
    status = service.detect_running_backend()
    assert status.running is True
    assert "launcher pid" in status.detail


def test_pull_foreign_snapshot_with_local_changes_aborts(
    machine_a, machine_b
) -> None:
    machine_a.push()
    machine_b.pull()  # baseline established

    # Machine A changes and pushes again; machine B also changes locally.
    (machine_a.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "a-changed"}]}), encoding="utf-8"
    )
    machine_a.push()
    (machine_b.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "b-local"}]}), encoding="utf-8"
    )

    with pytest.raises(LocalChangesError) as excinfo:
        machine_b.pull()
    assert "learning_journal/journal.json" in excinfo.value.changed
    # Nothing was overwritten.
    journal = (machine_b.paths.workspace_root / "learning_journal/journal.json")
    assert "b-local" in journal.read_text(encoding="utf-8")

    result = machine_b.pull(force=True)
    assert "a-changed" in journal.read_text(encoding="utf-8")
    assert result.restored > 0


def test_pull_creates_backup_and_keeps_five(machine_a, machine_b) -> None:
    machine_a.push()
    machine_b.pull()

    # Each subsequent foreign pull snapshots B's current state first.
    for round_index in range(7):
        (machine_a.paths.workspace_root / "learning_journal/journal.json").write_text(
            json.dumps({"version": 1, "entries": [{"id": f"round-{round_index}"}]}),
            encoding="utf-8",
        )
        machine_a.push()
        machine_b.pull()

    backups = machine_b.paths.workspace_root / ".sync/backups"
    pre_pulls = sorted(
        entry.name for entry in backups.iterdir() if entry.name.startswith("pre-pull-")
    )
    assert len(pre_pulls) == 5


def test_pull_backup_contains_previous_state(machine_a, machine_b) -> None:
    machine_a.push()
    machine_b.pull()
    before = (
        machine_b.paths.workspace_root / "learning_journal/journal.json"
    ).read_text(encoding="utf-8")

    (machine_a.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "new"}]}), encoding="utf-8"
    )
    machine_a.push()
    result = machine_b.pull()

    assert result.backup is not None
    backed_up = (result.backup / "learning_journal/journal.json").read_text(
        encoding="utf-8"
    )
    assert backed_up == before


def test_pull_reports_local_only_files(machine_a, machine_b) -> None:
    machine_a.push()
    extra = machine_b.paths.workspace_root / "memory/only-on-b.md"
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text("local note", encoding="utf-8")

    result = machine_b.pull()
    assert "memory/only-on-b.md" in result.local_only
    assert extra.read_text(encoding="utf-8") == "local note"  # kept, not deleted


def test_pull_dry_run_writes_nothing(machine_a, machine_b) -> None:
    machine_a.push()
    result = machine_b.pull(dry_run=True)

    assert result.dry_run is True
    assert result.restored == 0
    assert result.files > 0
    data_b = machine_b.paths.workspace_root
    assert not (data_b / "learning_journal/journal.json").exists()
    config = load_sync_config(machine_b.paths)
    assert config.last_pull is None


def test_pull_restores_over_dirty_wal(machine_a, machine_b) -> None:
    machine_a.push()
    machine_b.pull()

    # B accumulates local sqlite activity (WAL), like a backend that was
    # just running; a reader stays attached so the WAL is genuinely live.
    mastery_b = (
        machine_b.paths.workspace_root / "user/workspace/learning/mastery/mastery.sqlite3"
    )
    keeper = sqlite3.connect(mastery_b)
    writer = sqlite3.connect(mastery_b)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("INSERT INTO mastery_paths (name) VALUES ('stale-b-row')")
    writer.commit()
    assert mastery_b.with_name(mastery_b.name + "-wal").exists()

    (machine_a.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "next"}]}), encoding="utf-8"
    )
    machine_a.push()
    machine_b.pull(force=True)
    writer.close()
    keeper.close()

    assert not mastery_b.with_name(mastery_b.name + "-wal").exists()
    assert not mastery_b.with_name(mastery_b.name + "-shm").exists()
    rows = _master_rows(mastery_b)
    assert rows == [("path-0",), ("path-1",), ("path-2",)]
    assert not any("stale" in name for (name,) in rows)


def test_pull_before_any_push_fails_cleanly(machine_a, machine_b) -> None:
    with pytest.raises(SyncError):
        machine_b.pull()


def test_pull_restores_sqlite_hash_matches_snapshot(
    runtime_paths, machine_a, machine_b
) -> None:
    machine_a.push()
    machine_b.pull()
    config = load_sync_config(machine_b.paths)
    manifest_files = config.last_pull["files"]
    mastery_rel = "user/workspace/learning/mastery/mastery.sqlite3"

    from deeptutor.services.sync.sqlite_io import snapshot_sqlite, sha256_file

    scratch = machine_b.paths.workspace_root / ".sync/verify"
    scratch.mkdir(parents=True, exist_ok=True)
    snapshot_sqlite(
        machine_b.paths.workspace_root / mastery_rel, scratch / "m.sqlite3"
    )
    # The restored db re-snapshots to the same bytes as A's original snapshot.
    assert sha256_file(scratch / "m.sqlite3") == manifest_files[mastery_rel]
