"""End-to-end two-machine scenarios over one bare remote.

Machine A and machine B are full SyncService instances on separate data
roots, exercising the workflow a user actually runs: work on one machine,
push, pull on the other, continue — including the race when both push
close together.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from deeptutor.services.path_service import PathService
from deeptutor.services.sync.service import LocalChangesError, SyncService

BRANCH = "deeptutor-sync"


@pytest.fixture(autouse=True)
def no_real_backend_probe(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "deeptutor.services.setup.get_backend_port", lambda *args, **kwargs: 1
    )


@pytest.fixture(autouse=True)
def unique_snapshot_ids(monkeypatch: pytest.MonkeyPatch):
    import itertools

    counter = itertools.count()

    def fake(machine: str, now=None) -> str:
        return f"20261210-{130000 + next(counter):06d}-{machine[:8]}"

    monkeypatch.setattr("deeptutor.services.sync.service.new_snapshot_id", fake)


@pytest.fixture
def machine_a(runtime_paths, seed_learning, remote_url) -> SyncService:
    service = SyncService(runtime_paths)
    service.init(remote_url, BRANCH)
    return service


def _machine(tmp_path: Path, name: str, remote_url: str) -> SyncService:
    home = tmp_path / name
    home.mkdir()
    paths = PathService(workspace_root=home / "data")
    service = SyncService(paths)
    service.init(remote_url, BRANCH)
    return service


@pytest.fixture
def machine_b(tmp_path, remote_url) -> SyncService:
    return _machine(tmp_path, "machine-b", remote_url)


def _mastery_rows(db: Path) -> list[tuple]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return list(conn.execute("SELECT name FROM mastery_paths ORDER BY id"))
    finally:
        conn.close()


def test_full_cycle_a_push_b_pull_b_push_a_pull(machine_a, machine_b, tmp_path):
    data_a = machine_a.paths.workspace_root
    data_b = machine_b.paths.workspace_root

    # A works and pushes.
    (data_a / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "a1", "note": "studied ch.1"}]}),
        encoding="utf-8",
    )
    machine_a.push()

    # B pulls and continues the work.
    machine_b.pull()
    journal_b = data_b / "learning_journal/journal.json"
    assert "a1" in journal_b.read_text(encoding="utf-8")
    journal_b.write_text(
        json.dumps({"version": 1, "entries": [{"id": "a1"}, {"id": "b1", "note": "ch.2"}]}),
        encoding="utf-8",
    )
    conn = sqlite3.connect(
        data_b / "user/workspace/learning/mastery/mastery.sqlite3"
    )
    conn.execute("INSERT INTO mastery_paths (name) VALUES ('from-b')")
    conn.commit()
    conn.close()
    machine_b.push()

    # A pulls B's continuation.
    result = machine_a.pull()
    from deeptutor.services.sync.config import read_machine_id

    assert result.machine_id == read_machine_id(machine_b.paths)
    assert result.machine_id != read_machine_id(machine_a.paths)
    journal_a = data_a / "learning_journal/journal.json"
    assert "b1" in journal_a.read_text(encoding="utf-8")
    rows = _mastery_rows(data_a / "user/workspace/learning/mastery/mastery.sqlite3")
    assert ("from-b",) in rows
    # And A is now in sync with its baseline.
    status = machine_a.status()
    assert status.drift == "in sync"


def test_pull_list_and_older_snapshot_selection(machine_a, machine_b):
    first = machine_a.push()
    (machine_a.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "v2"}]}), encoding="utf-8"
    )
    second = machine_a.push()

    listing = machine_b.pull(list_only=True)
    assert isinstance(listing, list)
    assert [item.snapshot_id for item in listing] == [second.snapshot_id, first.snapshot_id]

    machine_b.pull()
    machine_b.pull(snapshot_id=first.snapshot_id, force=True)
    journal = (machine_b.paths.workspace_root / "learning_journal/journal.json").read_text(
        encoding="utf-8"
    )
    assert "v2" not in journal


def test_foreign_pull_with_unpushed_local_work_aborts(machine_a, machine_b, tmp_path):
    machine_a.push()
    machine_b.pull()

    # B works locally; A also pushes something newer.
    (machine_b.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "b-work"}]}), encoding="utf-8"
    )
    (machine_a.paths.workspace_root / "memory/L2-summary.md").write_text(
        "# newer from A\n", encoding="utf-8"
    )
    machine_a.push()

    with pytest.raises(LocalChangesError):
        machine_b.pull()
    journal = machine_b.paths.workspace_root / "learning_journal/journal.json"
    assert "b-work" in journal.read_text(encoding="utf-8")

    # Pushing B's work syncs it: B's own snapshot is now the latest, so the
    # next pull restores B's own state (a no-op) without any gate.
    machine_b.push()
    own_pull = machine_b.pull()
    assert "b-work" in journal.read_text(encoding="utf-8")

    # When A pushes after that, B has no unsynced work, so pulling A's
    # snapshot is allowed: the latest snapshot wins, the local journal
    # regresses to A's version, and the pre-pull backup retains B's copy.
    (machine_a.paths.workspace_root / "memory/L1-trace.md").write_text(
        "# trace from A\n", encoding="utf-8"
    )
    machine_a.push()
    result = machine_b.pull()
    assert "newer from A" in (
        machine_b.paths.workspace_root / "memory/L2-summary.md"
    ).read_text(encoding="utf-8")
    assert result.backup is not None
    assert "b-work" in (
        result.backup / "learning_journal/journal.json"
    ).read_text(encoding="utf-8")
    # B's pushed snapshot is still in the remote history.
    listing = machine_b.pull(list_only=True)
    assert isinstance(listing, list)
    assert own_pull.snapshot_id in {item.snapshot_id for item in listing}


def test_push_only_machine_is_protected_by_push_baseline(machine_a, machine_b):
    """A machine that pushed but never pulled still refuses blind overwrites."""

    machine_a.push()
    # A works after its push, then B pushes newer state.
    (machine_a.paths.workspace_root / "learning_journal/journal.json").write_text(
        json.dumps({"version": 1, "entries": [{"id": "a-unpushed"}]}), encoding="utf-8"
    )
    b_memory = machine_b.paths.workspace_root / "memory/L2-summary.md"
    b_memory.parent.mkdir(parents=True, exist_ok=True)
    b_memory.write_text("# from B\n", encoding="utf-8")
    machine_b.push()

    with pytest.raises(LocalChangesError) as excinfo:
        machine_a.pull()
    assert "learning_journal/journal.json" in excinfo.value.changed

    result = machine_a.pull(force=True)
    assert result.restored > 0
    assert (
        machine_a.paths.workspace_root / "memory/L2-summary.md"
    ).read_text(encoding="utf-8") == "# from B\n"


def test_interleaved_pushes_recover(machine_a, machine_b, monkeypatch):
    """B's push lands while A's push races it; both snapshots survive."""

    machine_a.push()
    machine_b.pull()

    # Simulate the race: while B is about to push (already refreshed), A's
    # snapshot arrives on the remote. B's push must rebase and succeed.
    import deeptutor.services.sync.service as service_mod

    real_commit_and_push = service_mod.commit_and_push
    state = {"injected": False}

    def racing_commit_and_push(repo, runner, branch, message):
        if not state["injected"]:
            state["injected"] = True
            machine_a.push()
        return real_commit_and_push(repo, runner, branch, message)

    monkeypatch.setattr(service_mod, "commit_and_push", racing_commit_and_push)
    result = machine_b.push()
    monkeypatch.undo()

    listing = machine_b.pull(list_only=True)
    assert isinstance(listing, list)
    machines = {item.machine_id for item in listing}
    assert len(machines) == 2  # both machines' snapshots are on the remote
    assert listing[0].snapshot_id == result.snapshot_id or any(
        item.snapshot_id == result.snapshot_id for item in listing
    )
