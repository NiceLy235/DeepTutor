"""Configuration and machine identity for ``deeptutor sync``.

Sync state lives in two small files next to the data it describes:

* ``data/user/settings/sync.json`` — the user-visible configuration written
  by ``deeptutor sync init`` and updated by every push/pull.  It deliberately
  does NOT go into ``integrations.json``: the runtime-settings normalizer
  drops unknown keys, so a dedicated file keeps the schema ours alone.
* ``data/.sync/machine_id`` — a one-time uuid that identifies this machine in
  snapshot ids and prune decisions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any
import uuid

from deeptutor.__version__ import __version__
from deeptutor.services.file_io import atomic_write_json, read_text
from deeptutor.services.path_service import PathService

#: Bump when the ``sync.json`` schema changes in a way old code cannot read.
SYNC_CONFIG_VERSION = 1

#: The only branch ``deeptutor sync`` ever fetches, checks out, or pushes.
DEFAULT_SYNC_BRANCH = "deeptutor-sync"


class SyncError(Exception):
    """Base class for every ``deeptutor sync`` failure."""


class SyncNotInitialized(SyncError):
    """A sync command ran before ``deeptutor sync init``."""


@dataclass
class SyncConfig:
    """User-visible sync configuration persisted as ``sync.json``."""

    remote_url: str
    branch: str = DEFAULT_SYNC_BRANCH
    initialized_at: str | None = None
    deeptutor_version: str | None = None
    last_push: dict[str, Any] | None = None
    last_pull: dict[str, Any] | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"version": SYNC_CONFIG_VERSION}
        payload.update(asdict(self))
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "SyncConfig":
        version = payload.get("version")
        if version != SYNC_CONFIG_VERSION:
            raise SyncError(
                f"Unsupported sync config version {version!r}; "
                f"this DeepTutor understands version {SYNC_CONFIG_VERSION}."
            )
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in payload.items() if key in known})


def sync_dir(paths: PathService) -> Path:
    """Local staging root: ``data/.sync`` (never part of any snapshot)."""

    return paths.workspace_root / ".sync"


def config_path(paths: PathService) -> Path:
    return paths.get_settings_file("sync")


def load_sync_config(paths: PathService) -> SyncConfig | None:
    """Return the saved config, or ``None`` when sync was never initialized."""

    path = config_path(paths)
    if not path.exists():
        return None
    try:
        payload = json.loads(read_text(path))
    except (ValueError, UnicodeError) as exc:
        raise SyncError(f"Sync config is not valid JSON: {path} ({exc})") from exc
    if not isinstance(payload, dict):
        raise SyncError(f"Sync config must contain a JSON object: {path}")
    try:
        return SyncConfig.from_payload(payload)
    except TypeError as exc:
        raise SyncError(f"Sync config has unexpected fields: {path} ({exc})") from exc


def save_sync_config(paths: PathService, config: SyncConfig) -> None:
    paths.ensure_settings_dir()
    atomic_write_json(config_path(paths), config.to_payload())


def machine_id(paths: PathService) -> str:
    """Return this machine's stable id, creating it once.

    The file is written with owner-only permissions and never regenerated:
    two machines that ever exchanged snapshots must keep distinct ids, and
    ``--prune-keep`` relies on the id to only ever delete this machine's own
    snapshots.
    """

    root = sync_dir(paths)
    path = root / "machine_id"
    existing = read_machine_id(paths)
    if existing:
        return existing
    value = uuid.uuid4().hex
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(value)
    except FileExistsError:
        return read_text(path).strip()
    return value


def read_machine_id(paths: PathService) -> str | None:
    """The stored machine id, or ``None``; never creates anything."""

    path = sync_dir(paths) / "machine_id"
    if not path.exists():
        return None
    value = read_text(path).strip()
    return value or None


def deeptutor_version() -> str:
    return __version__


__all__ = [
    "DEFAULT_SYNC_BRANCH",
    "SYNC_CONFIG_VERSION",
    "SyncConfig",
    "SyncError",
    "SyncNotInitialized",
    "config_path",
    "deeptutor_version",
    "load_sync_config",
    "machine_id",
    "read_machine_id",
    "save_sync_config",
    "sync_dir",
]
