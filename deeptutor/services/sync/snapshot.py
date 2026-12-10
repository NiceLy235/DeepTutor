"""Snapshot manifests: the snapshot tree's table of contents.

Remote layout::

    deeptutor/snapshots/<snapshot-id>/manifest.json
    deeptutor/snapshots/<snapshot-id>/<data-root-relative mirror tree>/

``<snapshot-id>`` is ``<YYYYMMDD-HHMMSS>-<machine8>`` (UTC).  "The latest
snapshot" is whatever manifest has the newest ``created_at`` — there is
deliberately no pointer file, because two machines pushing concurrently
would constantly conflict over it.  The legacy ``deeptutor/sync/snapshot.json``
in some remotes is an abandoned experiment and is ignored.

Manifests come from the remote and are therefore untrusted input: every path
they name goes through :func:`safe_target` before anything is written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from deeptutor.services.file_io import atomic_write_json, read_text
from deeptutor.services.sync.config import SyncError

MANIFEST_VERSION = 1

#: Snapshot tree location, relative to the staging clone root.
SNAPSHOTS_DIR = Path("deeptutor") / "snapshots"

#: Snapshot ids are timestamp + machine fragment: ``20261210-114512-a1b2c3d4``.
SNAPSHOT_ID_PATTERN = re.compile(r"^[0-9]{8}-[0-9]{6}-[A-Za-z0-9._-]+$")


class SnapshotError(SyncError):
    """A snapshot manifest is missing, unreadable, or malformed."""


class UnsafeTargetError(SnapshotError):
    """A manifest path tried to escape the snapshot or data tree."""


@dataclass(frozen=True)
class ManifestFile:
    relpath: str  # posix, relative to the data root — also the tree key
    sha256: str
    size: int
    sqlite: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {
            "relpath": self.relpath,
            "sha256": self.sha256,
            "size": self.size,
            "sqlite": self.sqlite,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "ManifestFile":
        if not isinstance(payload, dict):
            raise SnapshotError("manifest file entry must be an object")
        relpath = payload.get("relpath")
        sha256 = payload.get("sha256")
        size = payload.get("size")
        if not isinstance(relpath, str) or not relpath:
            raise SnapshotError("manifest file entry is missing relpath")
        _validate_relpath(relpath, error=SnapshotError)
        if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise SnapshotError(f"manifest file entry has a bad sha256: {relpath!r}")
        if not isinstance(size, int) or size < 0:
            raise SnapshotError(f"manifest file entry has a bad size: {relpath!r}")
        return cls(
            relpath=relpath,
            sha256=sha256,
            size=size,
            sqlite=bool(payload.get("sqlite", False)),
        )


@dataclass
class SnapshotManifest:
    snapshot_id: str
    machine_id: str
    created_at: str  # ISO 8601, UTC
    deeptutor_version: str
    files: list[ManifestFile] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": MANIFEST_VERSION,
            "snapshot_id": self.snapshot_id,
            "machine_id": self.machine_id,
            "created_at": self.created_at,
            "deeptutor_version": self.deeptutor_version,
            "files": [entry.to_payload() for entry in self.files],
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "SnapshotManifest":
        if not isinstance(payload, dict):
            raise SnapshotError("manifest must be a JSON object")
        if payload.get("version") != MANIFEST_VERSION:
            raise SnapshotError(
                f"unsupported manifest version {payload.get('version')!r}"
            )
        snapshot_id = payload.get("snapshot_id")
        machine_id = payload.get("machine_id")
        created_at = payload.get("created_at")
        if not all(
            isinstance(value, str) and value
            for value in (snapshot_id, machine_id, created_at)
        ):
            raise SnapshotError("manifest is missing identity fields")
        files_payload = payload.get("files")
        if not isinstance(files_payload, list):
            raise SnapshotError("manifest files must be a list")
        manifest = cls(
            snapshot_id=snapshot_id,
            machine_id=machine_id,
            created_at=created_at,
            deeptutor_version=str(payload.get("deeptutor_version", "")),
            files=[ManifestFile.from_payload(entry) for entry in files_payload],
        )
        return manifest


@dataclass(frozen=True)
class SnapshotSummary:
    snapshot_id: str
    machine_id: str
    created_at: str
    deeptutor_version: str
    file_count: int
    total_bytes: int


def valid_snapshot_id(snapshot_id: str) -> bool:
    return bool(SNAPSHOT_ID_PATTERN.fullmatch(snapshot_id))


def snapshot_dir(snapshot_id: str) -> Path:
    if not valid_snapshot_id(snapshot_id):
        raise SnapshotError(f"invalid snapshot id: {snapshot_id!r}")
    return SNAPSHOTS_DIR / snapshot_id


def manifest_relpath(snapshot_id: str) -> Path:
    return snapshot_dir(snapshot_id) / "manifest.json"


def save_manifest(repo: Path, manifest: SnapshotManifest) -> Path:
    path = repo / manifest_relpath(manifest.snapshot_id)
    atomic_write_json(path, manifest.to_payload())
    return path


def load_manifest(repo: Path, snapshot_id: str) -> SnapshotManifest:
    path = repo / manifest_relpath(snapshot_id)
    if not path.is_file():
        raise SnapshotError(f"snapshot not found: {snapshot_id}")
    try:
        payload = json.loads(read_text(path))
    except (ValueError, UnicodeError) as exc:
        raise SnapshotError(f"manifest is not valid JSON: {path} ({exc})") from exc
    manifest = SnapshotManifest.from_payload(payload)
    if manifest.snapshot_id != snapshot_id:
        raise SnapshotError(
            f"manifest snapshot_id {manifest.snapshot_id!r} does not match "
            f"requested {snapshot_id!r}"
        )
    return manifest


def _parse_created_at(value: str) -> datetime:
    text = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SnapshotError(f"manifest has an unreadable created_at: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def list_snapshots(repo: Path) -> list[SnapshotSummary]:
    """All snapshots in the staging clone, newest first.

    Unreadable or malformed manifests are skipped, not fatal: one bad
    snapshot from a third machine must not block pulling a good one.
    """

    root = repo / SNAPSHOTS_DIR
    if not root.is_dir():
        return []
    summaries: list[SnapshotSummary] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not valid_snapshot_id(entry.name):
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = load_manifest(repo, entry.name)
        except SnapshotError:
            continue
        summaries.append(
            SnapshotSummary(
                snapshot_id=manifest.snapshot_id,
                machine_id=manifest.machine_id,
                created_at=manifest.created_at,
                deeptutor_version=manifest.deeptutor_version,
                file_count=len(manifest.files),
                total_bytes=sum(item.size for item in manifest.files),
            )
        )
    summaries.sort(key=lambda item: (_parse_created_at(item.created_at), item.snapshot_id))
    summaries.reverse()
    return summaries


def _validate_relpath(relpath: str, *, error: type[Exception]) -> tuple[str, ...]:
    """Lexical validation shared by manifest parsing and filesystem use.

    Returns the path's components.  ``error`` selects the exception class
    (:class:`SnapshotError` while parsing, :class:`UnsafeTargetError` when
    the path is about to touch the filesystem).
    """

    if not isinstance(relpath, str) or not relpath:
        raise error("empty path")
    if "\\" in relpath:
        raise error(f"backslash in path: {relpath!r}")
    pure = PurePosixPath(relpath)
    if pure.is_absolute():
        raise error(f"absolute path: {relpath!r}")
    if re.match(r"^[A-Za-z]:", relpath):
        raise error(f"windows drive path: {relpath!r}")
    # Validate raw segments: pathlib would silently normalize "." and "//"
    # away, and manifests should carry canonical posix relpaths only.
    segments = relpath.split("/")
    if any(segment in {"", ".", ".."} for segment in segments):
        raise error(f"relative path component in {relpath!r}")
    if any("\x00" in segment for segment in segments):
        raise error(f"NUL in path: {relpath!r}")
    return tuple(pure.parts)


def safe_target(base: Path, relpath: str) -> Path:
    """Resolve *relpath* under *base*, refusing anything that could escape.

    Manifest relpaths arrive from the remote and are untrusted.  Rejected:
    absolute paths, Windows drive letters, backslashes, ``.``/``..``
    components, and any path whose resolution leaves *base* (including
    through symlinks created inside the tree).
    """

    parts = _validate_relpath(relpath, error=UnsafeTargetError)
    candidate = base.joinpath(*parts)
    resolved_base = base.resolve()
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise UnsafeTargetError(f"cannot resolve {relpath!r}: {exc}") from exc
    if resolved != resolved_base and resolved_base not in resolved.parents:
        raise UnsafeTargetError(f"path escapes the target root: {relpath!r}")
    return candidate


def new_snapshot_id(machine_id: str, now: datetime | None = None) -> str:
    """Build ``<YYYYMMDD-HHMMSS>-<machine8>`` for a UTC moment."""

    moment = now or datetime.now(timezone.utc)
    return f"{moment.strftime('%Y%m%d-%H%M%S')}-{machine_id[:8]}"


__all__ = [
    "MANIFEST_VERSION",
    "SNAPSHOTS_DIR",
    "ManifestFile",
    "SnapshotError",
    "SnapshotManifest",
    "SnapshotSummary",
    "UnsafeTargetError",
    "list_snapshots",
    "load_manifest",
    "manifest_relpath",
    "new_snapshot_id",
    "safe_target",
    "save_manifest",
    "snapshot_dir",
    "valid_snapshot_id",
]
