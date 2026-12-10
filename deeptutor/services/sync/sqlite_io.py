"""Safe sqlite and byte-file handling for sync snapshots.

Two rules keep snapshots and restores non-corrupting:

* **Never byte-copy a live sqlite database.**  The main file alone is not a
  consistent state when the database runs in WAL mode — rows may live only in
  ``-wal``.  :func:`snapshot_sqlite` uses the stdlib online-backup API, which
  produces a standalone, consistent copy including un-checkpointed WAL
  content.
* **Never restore the main file beside an old sidecar.**  Replaying a stale
  ``-wal`` against fresh main-file bytes is the fastest way to corrupt a
  database, so :func:`restore_sqlite` unlinks ``-wal``/``-shm``/``-journal``
  immediately before replacing the main file.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from deeptutor.services.file_io import _atomic_replace, _retry_permission_error
from deeptutor.services.sync.config import SyncError

_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


class SqliteSyncError(SyncError):
    """A sqlite snapshot or restore could not be completed safely."""


def sqlite_sidecars(path: Path) -> tuple[Path, ...]:
    """The WAL/journal sidecar paths that belong to *path*."""

    return tuple(path.with_name(path.name + suffix) for suffix in _SIDECAR_SUFFIXES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Write *data* to *path* atomically with owner-only permissions."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=str(path.parent), prefix=path.name + ".", suffix=".tmp", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_path, mode)
        _atomic_replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def snapshot_sqlite(src: Path, dst: Path) -> None:
    """Copy live sqlite *src* to *dst* as a standalone, consistent file.

    Works while other connections hold the source open, and includes rows
    that exist only in the write-ahead log.  The destination is verified with
    ``PRAGMA integrity_check`` before it replaces any previous snapshot.
    """

    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        raise SqliteSyncError(f"sqlite source is missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = dst.with_name(f"{dst.name}.snapshot-{os.getpid()}.tmp")
    temporary_path.unlink(missing_ok=True)
    try:
        source = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        try:
            target = sqlite3.connect(str(temporary_path))
            try:
                source.backup(target)
                row = target.execute("PRAGMA integrity_check").fetchone()
                if row is None or row[0] != "ok":
                    detail = row[0] if row else "no result"
                    raise SqliteSyncError(
                        f"integrity_check failed while snapshotting {src}: {detail}"
                    )
            finally:
                target.close()
        finally:
            source.close()
        _fsync_file(temporary_path)
        _atomic_replace(temporary_path, dst)
    finally:
        temporary_path.unlink(missing_ok=True)


def restore_sqlite(src: Path, dst: Path) -> None:
    """Install snapshot *src* as live database *dst*.

    Any stale ``-wal``/``-shm``/``-journal`` beside *dst* is removed just
    before the main file is replaced, so the restored database never replays
    an old log on top of new bytes.  What is lost is at most WAL data that was
    never checkpointed — the pre-pull backup retains it.
    """

    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        raise SqliteSyncError(f"sqlite snapshot is missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = dst.with_name(f"{dst.name}.restore-{os.getpid()}.tmp")
    temporary_path.unlink(missing_ok=True)
    try:
        _retry_permission_error(
            lambda: shutil.copyfile(src, temporary_path), max_retries=5
        )
        _fsync_file(temporary_path)
        for sidecar in sqlite_sidecars(dst):
            sidecar.unlink(missing_ok=True)
        _atomic_replace(temporary_path, dst)
    finally:
        temporary_path.unlink(missing_ok=True)


__all__ = [
    "SqliteSyncError",
    "atomic_write_bytes",
    "restore_sqlite",
    "sha256_file",
    "snapshot_sqlite",
    "sqlite_sidecars",
]
