"""Orchestration for ``deeptutor sync``: init, push, pull, status.

The service is deliberately explicit about its inputs: every entry point
takes a :class:`~deeptutor.services.path_service.PathService` so tests (and
multi-user runtimes) can point it at any data root.

Push never writes local learning data; pull writes nothing until every
network operation has succeeded.  Both hold ``data/.sync/sync.lock`` for
their whole run, so a push and a pull from two terminals on one machine
cannot interleave.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Iterator

from deeptutor.services.path_service import PathService
from deeptutor.services.session.migration_lock import exclusive_lock
from deeptutor.services.sync.allowlist import CollectedFile, collect_files
from deeptutor.services.sync.config import (
    DEFAULT_SYNC_BRANCH,
    SyncConfig,
    SyncError,
    SyncNotInitialized,
    deeptutor_version,
    load_sync_config,
    machine_id,
    save_sync_config,
)
from deeptutor.services.sync.git_backend import GitError, GitRunner
from deeptutor.services.sync.snapshot import (
    SNAPSHOTS_DIR,
    ManifestFile,
    SnapshotManifest,
    load_manifest,
    new_snapshot_id,
    save_manifest,
)
from deeptutor.services.sync.sqlite_io import sha256_file, snapshot_sqlite
from deeptutor.services.sync.staging import (
    PushConflict,
    bootstrap_orphan_branch,
    commit_and_push,
    prepare_staging,
    refresh_mirror,
    remote_head,
    staging_paths,
)

#: How many of this machine's own snapshots to keep on the remote.
DEFAULT_PRUNE_KEEP = 20

#: Push attempts before giving up (each with a fresh snapshot id).
_PUSH_ATTEMPTS = 3


@dataclass(frozen=True)
class InitResult:
    remote_url: str
    branch: str
    machine_id: str
    bootstrapped: bool


@dataclass(frozen=True)
class PushResult:
    snapshot_id: str
    commit: str
    machine_id: str
    files: int
    bytes: int
    pruned: list[str] = field(default_factory=list)


class SyncService:
    """Manually triggered sync of the core learning state."""

    def __init__(self, paths: PathService, runner: GitRunner | None = None):
        self.paths = paths
        self.runner = runner if runner is not None else GitRunner()

    # ── init ───────────────────────────────────────────────────────────

    def init(self, remote_url: str, branch: str = DEFAULT_SYNC_BRANCH) -> InitResult:
        """Configure the remote and make sure the sync branch exists.

        Nothing is written locally until the remote answers, so a typo in
        the URL leaves the machine exactly as it was.
        """

        if not remote_url or not remote_url.strip():
            raise SyncError("A repository URL is required.")
        remote_url = remote_url.strip()
        if not branch or not branch.strip() or branch.strip() != branch:
            raise SyncError("A branch name is required.")
        branch = branch.strip()
        if branch in {"HEAD", "main", "master"} or "/" in branch or branch.startswith("-"):
            raise SyncError(
                f"Refusing to use branch {branch!r}: sync needs its own branch "
                f"(default {DEFAULT_SYNC_BRANCH!r})."
            )

        machine = machine_id(self.paths)
        config = SyncConfig(
            remote_url=remote_url,
            branch=branch,
            initialized_at=_utc_now_iso(),
            deeptutor_version=deeptutor_version(),
        )
        repo = prepare_staging(self.paths, config, self.runner)
        # Validate the remote (and credentials) before recording anything.
        existing = remote_head(repo, self.runner, branch)
        bootstrapped = existing is None and bootstrap_orphan_branch(
            repo, self.runner, branch
        )
        save_sync_config(self.paths, config)
        return InitResult(
            remote_url=remote_url,
            branch=branch,
            machine_id=machine,
            bootstrapped=bootstrapped,
        )

    # ── push ───────────────────────────────────────────────────────────

    def push(self, prune_keep: int = DEFAULT_PRUNE_KEEP) -> PushResult:
        """Snapshot the allowlisted state and push it as a new snapshot.

        Local learning data is only ever read.  On a push race with another
        machine the snapshot is rebuilt under a fresh id up to three times,
        then :class:`~deeptutor.services.sync.staging.PushConflict` carries
        the local commit sha out for the CLI to report.
        """

        config = self._require_config()
        machine = machine_id(self.paths)
        with self._lock():
            repo = prepare_staging(self.paths, config, self.runner)
            self._ensure_remote_branch(repo, config)
            conflict: PushConflict | None = None
            for attempt in range(_PUSH_ATTEMPTS):
                snapshot_id = new_snapshot_id(machine)
                if attempt:
                    # Keep ids unique even within the same wall-clock second.
                    snapshot_id = f"{snapshot_id}-retry{attempt}"
                manifest = self._write_snapshot(repo, config, machine, snapshot_id)
                pruned = self._prune_own_snapshots(repo, machine, keep=prune_keep)
                try:
                    commit = commit_and_push(
                        repo,
                        self.runner,
                        config.branch,
                        f"deeptutor sync: snapshot {snapshot_id}",
                    )
                except PushConflict as exc:
                    # The snapshot tree collided with another machine's push
                    # even after rebasing: rebuild under a fresh id.
                    conflict = exc
                    try:
                        refresh_mirror(repo, self.runner, config.branch)
                    except GitError:
                        pass  # the next attempt surfaces a fresh error
                    continue
                self._record_push(config, manifest, commit)
                return PushResult(
                    snapshot_id=snapshot_id,
                    commit=commit,
                    machine_id=machine,
                    files=len(manifest.files),
                    bytes=sum(item.size for item in manifest.files),
                    pruned=pruned,
                )
            assert conflict is not None
            raise conflict

    # ── shared helpers ─────────────────────────────────────────────────

    def _require_config(self) -> SyncConfig:
        config = load_sync_config(self.paths)
        if config is None:
            raise SyncNotInitialized(
                "Sync is not configured on this machine. "
                "Run: deeptutor sync init --repo <git-url>"
            )
        return config

    @contextmanager
    def _lock(self) -> Iterator[None]:
        lock_path = staging_paths(self.paths).lock
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(lock_path):
            yield

    def _ensure_remote_branch(self, repo: Path, config: SyncConfig) -> None:
        if refresh_mirror(repo, self.runner, config.branch) is None:
            bootstrap_orphan_branch(repo, self.runner, config.branch)
            refresh_mirror(repo, self.runner, config.branch)

    def _write_snapshot(
        self,
        repo: Path,
        config: SyncConfig,
        machine: str,
        snapshot_id: str,
    ) -> SnapshotManifest:
        snapshot_root = repo / SNAPSHOTS_DIR / snapshot_id
        collected: list[CollectedFile] = collect_files(self.paths)
        entries: list[ManifestFile] = []
        for item in collected:
            target = snapshot_root / item.relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.is_sqlite:
                snapshot_sqlite(item.path, target)
            else:
                shutil.copyfile(item.path, target)
            entries.append(
                ManifestFile(
                    relpath=item.relpath,
                    sha256=sha256_file(target),
                    size=target.stat().st_size,
                    sqlite=item.is_sqlite,
                )
            )
        manifest = SnapshotManifest(
            snapshot_id=snapshot_id,
            machine_id=machine,
            created_at=_utc_now_iso(),
            deeptutor_version=deeptutor_version(),
            files=entries,
        )
        save_manifest(repo, manifest)
        return manifest

    def _prune_own_snapshots(self, repo: Path, machine: str, *, keep: int) -> list[str]:
        """Delete this machine's oldest snapshots beyond *keep*.

        Only manifests whose ``machine_id`` matches this machine are
        candidates: another machine's snapshots are never touched here.
        """

        if keep < 0:
            return []
        root = repo / SNAPSHOTS_DIR
        if not root.is_dir():
            return []
        own: list[tuple[str, str]] = []  # (created_at, snapshot_id)
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            try:
                manifest = load_manifest(repo, entry.name)
            except SyncError:
                continue
            if manifest.machine_id == machine:
                own.append((manifest.created_at, manifest.snapshot_id))
        own.sort()
        doomed = [snapshot_id for _, snapshot_id in own[: max(0, len(own) - keep)]]
        for snapshot_id in doomed:
            shutil.rmtree(root / snapshot_id, ignore_errors=True)
        return doomed

    def _record_push(
        self, config: SyncConfig, manifest: SnapshotManifest, commit: str
    ) -> None:
        config.last_push = {
            "snapshot_id": manifest.snapshot_id,
            "commit": commit,
            "at": _utc_now_iso(),
            "files": len(manifest.files),
            "bytes": sum(item.size for item in manifest.files),
        }
        save_sync_config(self.paths, config)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


__all__ = [
    "DEFAULT_PRUNE_KEEP",
    "InitResult",
    "PushResult",
    "SyncService",
]
