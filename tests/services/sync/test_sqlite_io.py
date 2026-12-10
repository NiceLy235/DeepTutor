"""Tests for sqlite snapshot/restore safety and byte-file helpers."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import stat

from deeptutor.services.sync import sqlite_io
from deeptutor.services.sync.sqlite_io import (
    atomic_write_bytes,
    restore_sqlite,
    sha256_file,
    snapshot_sqlite,
    sqlite_sidecars,
)


def _open_wal_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY, value TEXT)")
    return conn


def _rows(path: Path) -> list[tuple]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return list(conn.execute("SELECT id, value FROM rows ORDER BY id"))
    finally:
        conn.close()


def test_snapshot_includes_uncheckpointed_wal_rows(tmp_path: Path):
    live = tmp_path / "mastery.sqlite3"
    writer = _open_wal_db(live)
    # A second open connection keeps the WAL alive (closing the last
    # connection checkpoints it away), exactly like a running backend.
    keeper = sqlite3.connect(live)
    writer.executemany(
        "INSERT INTO rows (value) VALUES (?)", [(f"row-{i}",) for i in range(5)]
    )
    writer.commit()

    snapshot = tmp_path / "snapshots/mastery.sqlite3"
    snapshot_sqlite(live, snapshot)

    assert (tmp_path / "mastery.sqlite3-wal").exists(), "test setup: WAL must be live"
    assert not snapshot.with_name(snapshot.name + "-wal").exists()
    assert not snapshot.with_name(snapshot.name + "-shm").exists()
    assert len(_rows(snapshot)) == 5

    writer.close()
    keeper.close()


def test_snapshot_bytes_differ_from_naive_main_file_copy(tmp_path: Path):
    live = tmp_path / "mastery.sqlite3"
    writer = _open_wal_db(live)
    keeper = sqlite3.connect(live)
    writer.execute("INSERT INTO rows (value) VALUES ('only-in-wal')")
    writer.commit()

    snapshot = tmp_path / "snapshot.sqlite3"
    snapshot_sqlite(live, snapshot)

    # The main-file bytes alone cannot answer this query yet.
    naive = tmp_path / "naive.sqlite3"
    naive.write_bytes(live.read_bytes())
    assert _rows(snapshot) == [(1, "only-in-wal")]
    try:
        assert _rows(naive) != [(1, "only-in-wal")]
    except sqlite3.DatabaseError:
        pass  # a torn main file may refuse to open at all — also fine

    writer.close()
    keeper.close()


def test_snapshot_fails_cleanly_on_missing_source(tmp_path: Path):
    try:
        snapshot_sqlite(tmp_path / "missing.sqlite3", tmp_path / "out.sqlite3")
    except sqlite_io.SqliteSyncError:
        pass
    else:
        raise AssertionError("expected SqliteSyncError")
    assert not (tmp_path / "out.sqlite3").exists()


def test_restore_removes_stale_sidecars_and_is_byte_identical(tmp_path: Path):
    live = tmp_path / "mastery.sqlite3"
    writer = _open_wal_db(live)
    writer.executemany(
        "INSERT INTO rows (value) VALUES (?)", [(f"r{i}",) for i in range(3)]
    )
    writer.commit()

    snapshot = tmp_path / "snapshot.sqlite3"
    snapshot_sqlite(live, snapshot)
    expected_bytes = snapshot.read_bytes()

    # Dirty local state: old main file plus sidecars from an unrelated WAL.
    live.unlink()
    writer.close()
    other = _open_wal_db(live)
    other.executemany(
        "INSERT INTO rows (value) VALUES (?)", [("stale",)] * 2
    )
    other.commit()
    assert (tmp_path / "mastery.sqlite3-wal").exists()

    restore_sqlite(snapshot, live)

    assert live.read_bytes() == expected_bytes
    assert not (tmp_path / "mastery.sqlite3-wal").exists()
    assert not (tmp_path / "mastery.sqlite3-shm").exists()
    assert not (tmp_path / "mastery.sqlite3-journal").exists()
    assert len(_rows(live)) == 3
    other.close()


def test_restore_is_idempotent(tmp_path: Path):
    live = tmp_path / "db.sqlite3"
    writer = _open_wal_db(live)
    writer.execute("INSERT INTO rows (value) VALUES ('x')")
    writer.commit()
    writer.close()

    snapshot = tmp_path / "snapshot.sqlite3"
    snapshot_sqlite(live, snapshot)
    restore_sqlite(snapshot, live)
    first = sha256_file(live)
    restore_sqlite(snapshot, live)
    assert sha256_file(live) == first


def test_sqlite_sidecars(tmp_path: Path):
    db = tmp_path / "a.sqlite3"
    assert sqlite_sidecars(db) == (
        tmp_path / "a.sqlite3-wal",
        tmp_path / "a.sqlite3-shm",
        tmp_path / "a.sqlite3-journal",
    )


def test_atomic_write_bytes_creates_parents_and_mode(tmp_path: Path):
    target = tmp_path / "nested/dir/file.json"
    data = b'{"a": 1}'
    atomic_write_bytes(target, data)
    assert target.read_bytes() == data
    mode = stat.S_IMODE(target.stat().st_mode)
    assert mode == 0o600
    # Overwrite in place keeps content atomic and complete.
    atomic_write_bytes(target, b'{"a": 2}')
    assert target.read_bytes() == b'{"a": 2}'
    # No temp files left behind.
    assert sorted(p.name for p in target.parent.iterdir()) == ["file.json"]


def test_atomic_write_bytes_replaces_symlink_target_safely(tmp_path: Path):
    real = tmp_path / "real.json"
    real.write_bytes(b"old")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    atomic_write_bytes(link, b"new")
    # os.replace replaces the symlink itself, never writing through it.
    assert link.is_symlink() is False or link.read_bytes() == b"new"
    assert real.read_bytes() == b"old"


def test_sha256_file_matches_known_vector(tmp_path: Path):
    target = tmp_path / "f.bin"
    target.write_bytes(b"abc")
    assert sha256_file(target) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
