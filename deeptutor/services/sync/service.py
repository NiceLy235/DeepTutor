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
    SnapshotSummary,
    list_snapshots,
    load_manifest,
    new_snapshot_id,
    safe_target,
    save_manifest,
)
from deeptutor.services.sync.sqlite_io import (
    atomic_write_bytes,
    restore_sqlite,
    sha256_file,
    snapshot_sqlite,
)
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


@dataclass(frozen=True)
class PullResult:
    snapshot_id: str
    machine_id: str
    created_at: str
    commit: str
    files: int  # files in the snapshot manifest
    restored: int  # files actually written (0 when dry_run)
    bytes: int
    local_only: list[str] = field(default_factory=list)
    backup: Path | None = None
    dry_run: bool = False


@dataclass(frozen=True)
class BackendStatus:
    running: bool
    detail: str


@dataclass(frozen=True)
class SyncStatus:
    initialized: bool
    remote_url: str | None
    branch: str | None
    machine_id: str | None
    staging_ready: bool
    last_push: dict | None
    last_pull: dict | None
    local_files: int
    local_bytes: int
    drift: str
    changed_files: list[str] = field(default_factory=list)
    remote_head: str | None = None
    remote_error: str | None = None


class BackendRunningError(SyncError):
    """Pull refused because a DeepTutor backend appears to be running.

    A live backend holds learning state in memory and would overwrite the
    restored files; the CLI must warn loudly and require explicit consent.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(f"a DeepTutor backend appears to be running ({detail})")
        self.detail = detail


class LocalChangesError(SyncError):
    """Pull of another machine's snapshot would discard unpushed local work."""

    def __init__(self, changed: list[str]) -> None:
        self.changed = changed
        example = ", ".join(changed[:3])
        more = f" (+{len(changed) - 3} more)" if len(changed) > 3 else ""
        super().__init__(
            f"this machine has {len(changed)} file(s) that differ from the last "
            f"synced baseline ({example}{more}); pulling another machine's "
            f"snapshot would overwrite them"
        )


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

    # ── pull ───────────────────────────────────────────────────────────

    def pull(
        self,
        *,
        snapshot_id: str | None = None,
        list_only: bool = False,
        dry_run: bool = False,
        force: bool = False,
    ) -> "PullResult | list[SnapshotSummary]":
        """Fetch the latest (or a chosen) snapshot and restore it locally.

        All network work happens before the first local write.  Restoring
        another machine's snapshot over unsynced local changes requires
        ``force``; a running backend is refused outright without it.
        """

        config = self._require_config()
        machine = machine_id(self.paths)
        with self._lock():
            repo = prepare_staging(self.paths, config, self.runner)
            head = refresh_mirror(repo, self.runner, config.branch)
            if head is None:
                raise SyncError(
                    f"the remote has no {config.branch!r} branch yet; "
                    f"push a snapshot first"
                )
            summaries = list_snapshots(repo)
            if not summaries:
                raise SyncError("the remote sync branch has no readable snapshots")
            if list_only:
                return summaries

            if snapshot_id is None:
                selected = summaries[0]
            else:
                selected = next(
                    (item for item in summaries if item.snapshot_id == snapshot_id), None
                )
                if selected is None:
                    raise SyncError(
                        f"snapshot {snapshot_id!r} not found on the remote; "
                        f"use `sync pull --list` to see what exists"
                    )
            manifest = load_manifest(repo, selected.snapshot_id)

            if not force and not dry_run:
                backend = self.detect_running_backend()
                if backend.running:
                    raise BackendRunningError(backend.detail)

            if manifest.machine_id != machine and not force:
                changed = self._local_changes_vs_baseline(config)
                if changed:
                    raise LocalChangesError(changed)

            local_only = self._local_only_paths(manifest)
            if dry_run:
                return PullResult(
                    snapshot_id=manifest.snapshot_id,
                    machine_id=manifest.machine_id,
                    created_at=manifest.created_at,
                    commit=head,
                    files=len(manifest.files),
                    restored=0,
                    bytes=sum(entry.size for entry in manifest.files),
                    local_only=local_only,
                    backup=None,
                    dry_run=True,
                )

            backup = self._backup_before_pull()
            self._verify_manifest(repo, manifest)
            self._restore_manifest(repo, manifest)
            config.last_pull = {
                "snapshot_id": manifest.snapshot_id,
                "commit": head,
                "machine_id": manifest.machine_id,
                "at": _utc_now_iso(),
                "files": {
                    entry.relpath: entry.sha256 for entry in manifest.files
                },
            }
            save_sync_config(self.paths, config)
            return PullResult(
                snapshot_id=manifest.snapshot_id,
                machine_id=manifest.machine_id,
                created_at=manifest.created_at,
                commit=head,
                files=len(manifest.files),
                restored=len(manifest.files),
                bytes=sum(entry.size for entry in manifest.files),
                local_only=local_only,
                backup=backup,
            )

    # ── status ─────────────────────────────────────────────────────────

    def status(self, *, offline: bool = False) -> "SyncStatus":
        """A read-only overview: config, staging, remote head, local drift.

        Never mutates anything — not even the machine id file.
        """

        from deeptutor.services.sync.config import read_machine_id

        config = load_sync_config(self.paths)
        machine = read_machine_id(self.paths)
        repo = staging_paths(self.paths).repo
        staging_ready = (repo / ".git").exists()

        remote_sha: str | None = None
        remote_error: str | None = None
        if config is not None and not offline and staging_ready:
            try:
                remote_sha = remote_head(repo, self.runner, config.branch)
            except GitError as exc:
                remote_error = str(exc)

        local = collect_files(self.paths)
        drift = "no baseline yet"
        changed: list[str] = []
        if config is not None:
            baseline = self._baseline(config)
            if baseline is not None:
                current = self._local_file_hashes()
                changed = sorted(
                    relpath
                    for relpath, digest in current.items()
                    if relpath in baseline and baseline[relpath] != digest
                )
                changed.extend(sorted(set(baseline) - set(current)))
                drift = (
                    "in sync" if not changed else f"{len(changed)} file(s) changed locally"
                )

        return SyncStatus(
            initialized=config is not None,
            remote_url=config.remote_url if config else None,
            branch=config.branch if config else None,
            machine_id=machine,
            staging_ready=staging_ready,
            last_push=config.last_push if config else None,
            last_pull=config.last_pull if config else None,
            local_files=len(local),
            local_bytes=self._local_tree_size(local),
            drift=drift,
            changed_files=changed,
            remote_head=remote_sha,
            remote_error=remote_error,
        )

    @staticmethod
    def _local_tree_size(collected: list[CollectedFile]) -> int:
        total = 0
        for item in collected:
            try:
                total += item.path.stat().st_size
            except OSError:
                continue
        return total

    # ── backend detection ──────────────────────────────────────────────

    def detect_running_backend(self) -> BackendStatus:
        """Best-effort check for a live DeepTutor backend on this machine.

        Two signals, either one sufficient: the detached launcher's pid is
        alive, or ``/health/live`` answers on the configured backend port.
        """

        launcher = self._launcher_status()
        if launcher is not None:
            return launcher
        health = self._health_probe()
        if health is not None:
            return health
        return BackendStatus(running=False, detail="no live backend detected")

    def _launcher_status(self) -> BackendStatus | None:
        import json

        from deeptutor.runtime.process import is_process_alive

        state_path = self.paths.workspace_root / "user" / "runtime" / "launcher.json"
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
            pid = int(payload.get("pid") or 0)
        except (OSError, ValueError, TypeError):
            return None
        if pid > 0 and is_process_alive(pid):
            return BackendStatus(running=True, detail=f"launcher pid {pid} is alive")
        return None

    def _health_probe(self) -> BackendStatus | None:
        import urllib.error
        import urllib.request

        from deeptutor.services.setup import get_backend_port

        # Scope the port lookup to this service's own runtime home, not the
        # process working directory.
        port = get_backend_port(self.paths.project_root)
        url = f"http://127.0.0.1:{port}/health/live"
        # Never route the loopback probe through a configured proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(url, timeout=2.0) as response:
                if 200 <= response.status < 300:
                    return BackendStatus(running=True, detail=f"{url} answered")
        except (OSError, urllib.error.URLError):
            return None
        return None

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

    def _local_file_hashes(self) -> dict[str, str]:
        """Hash the current allowlist state, sqlite files via safe snapshots."""

        hashes: dict[str, str] = {}
        scratch = staging_paths(self.paths).root / "tmp"
        try:
            for item in collect_files(self.paths):
                if item.is_sqlite:
                    scratch.mkdir(parents=True, exist_ok=True)
                    temp = scratch / item.relpath.replace("/", "_")
                    snapshot_sqlite(item.path, temp)
                    hashes[item.relpath] = sha256_file(temp)
                    temp.unlink(missing_ok=True)
                else:
                    hashes[item.relpath] = sha256_file(item.path)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return hashes

    def _baseline(self, config: SyncConfig) -> dict[str, str] | None:
        """The newest known mapping of relpath -> sha256 for this machine.

        The last pull is the natural baseline; a machine that only pushes
        still gets one from its own last push's ``files_map``.
        """

        candidates: list[tuple[str, dict[str, str]]] = []
        pull = config.last_pull or {}
        if pull.get("files"):
            candidates.append((str(pull.get("at") or ""), dict(pull["files"])))
        push = config.last_push or {}
        if push.get("files_map"):
            candidates.append((str(push.get("at") or ""), dict(push["files_map"])))
        if not candidates:
            return None
        # Timestamps can tie (ISO seconds); the sort must never fall through
        # to comparing the dicts themselves.
        candidates.sort(key=lambda item: item[0])
        return candidates[-1][1]

    def _local_changes_vs_baseline(self, config: SyncConfig) -> list[str]:
        """Files whose local state diverges from the last synced baseline.

        Only files that were part of the baseline count: those are the ones
        a foreign snapshot would overwrite or resurrect.  Brand-new local
        files are not blockers — pull reports them as local-only and leaves
        them alone.
        """

        baseline: dict[str, str] = dict(self._baseline(config) or {})
        current = self._local_file_hashes()
        changed = [
            relpath
            for relpath, digest in current.items()
            if relpath in baseline and baseline[relpath] != digest
        ]
        changed.extend(sorted(set(baseline) - set(current)))
        return sorted(changed)

    def _local_only_paths(self, manifest: SnapshotManifest) -> list[str]:
        snapshotted = {entry.relpath for entry in manifest.files}
        return sorted(
            item.relpath for item in collect_files(self.paths)
            if item.relpath not in snapshotted
        )

    def _backup_before_pull(self) -> Path | None:
        """Copy the current allowlist state to data/.sync/backups (keep 5)."""

        collected = collect_files(self.paths)
        if not collected:
            return None
        # Microsecond precision: several pulls within one second each keep
        # their own backup directory.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        dest = staging_paths(self.paths).backups / f"pre-pull-{stamp}"
        for item in collected:
            target = dest / item.relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.is_sqlite:
                snapshot_sqlite(item.path, target)
            else:
                shutil.copyfile(item.path, target)
        self._prune_backups()
        return dest

    def _prune_backups(self, keep: int = 5) -> None:
        backups = staging_paths(self.paths).backups
        if not backups.is_dir():
            return
        pre_pulls = sorted(
            entry for entry in backups.iterdir()
            if entry.is_dir() and entry.name.startswith("pre-pull-")
        )
        for stale in pre_pulls[: max(0, len(pre_pulls) - keep)]:
            shutil.rmtree(stale, ignore_errors=True)

    def _verify_manifest(self, repo: Path, manifest: SnapshotManifest) -> None:
        snapshot_root = repo / SNAPSHOTS_DIR / manifest.snapshot_id
        for entry in manifest.files:
            source = safe_target(snapshot_root, entry.relpath)
            if not source.is_file():
                raise SyncError(
                    f"snapshot {manifest.snapshot_id} is missing {entry.relpath!r}"
                )
            if source.stat().st_size != entry.size:
                raise SyncError(
                    f"size mismatch for {entry.relpath!r} in {manifest.snapshot_id}"
                )
            if sha256_file(source) != entry.sha256:
                raise SyncError(
                    f"sha256 mismatch for {entry.relpath!r} in "
                    f"{manifest.snapshot_id}; the snapshot is corrupt"
                )

    def _restore_manifest(self, repo: Path, manifest: SnapshotManifest) -> None:
        snapshot_root = repo / SNAPSHOTS_DIR / manifest.snapshot_id
        for entry in manifest.files:
            source = safe_target(snapshot_root, entry.relpath)
            target = safe_target(self.paths.workspace_root, entry.relpath)
            if entry.sqlite:
                restore_sqlite(source, target)
            else:
                atomic_write_bytes(target, source.read_bytes())

    def _record_push(
        self, config: SyncConfig, manifest: SnapshotManifest, commit: str
    ) -> None:
        config.last_push = {
            "snapshot_id": manifest.snapshot_id,
            "commit": commit,
            "at": _utc_now_iso(),
            "files": len(manifest.files),
            "bytes": sum(item.size for item in manifest.files),
            # Baseline for machines that push but have never pulled.
            "files_map": {entry.relpath: entry.sha256 for entry in manifest.files},
        }
        save_sync_config(self.paths, config)


def _utc_now_iso() -> str:
    # Microsecond precision keeps ordering unambiguous when several sync
    # records (push, then pull) land within the same second — the baseline
    # picker relies on comparing these strings.
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


__all__ = [
    "DEFAULT_PRUNE_KEEP",
    "BackendRunningError",
    "BackendStatus",
    "InitResult",
    "LocalChangesError",
    "PullResult",
    "PushResult",
    "SyncService",
    "SyncStatus",
]
