"""CLI commands for ``deeptutor sync`` (manual learning-data sync)."""

from __future__ import annotations

from pathlib import Path

import typer

from .common import console


def _service(home: Path | None):
    """Resolve the data root, then build a SyncService against it.

    Imports stay inside the command so ``deeptutor --help`` stays fast and
    CLI-only installs never touch server/web modules.
    """

    from .setup_config import select_runtime_home

    select_runtime_home(home)
    from deeptutor.services.path_service import get_path_service
    from deeptutor.services.sync import SyncService

    return SyncService(get_path_service())


def register(app: typer.Typer) -> None:
    @app.command("init")
    def init(
        repo: str = typer.Option(..., "--repo", help="Git URL of the memories repository."),
        branch: str = typer.Option(
            "deeptutor-sync", "--branch", help="Dedicated sync branch (never main)."
        ),
        home: Path | None = typer.Option(None, "--home", help="Runtime workspace root."),
    ) -> None:
        """Configure sync for this machine and create the sync branch."""
        from deeptutor.services.sync import SyncError

        service = _service(home)
        try:
            result = service.init(repo, branch)
        except SyncError as exc:
            console.print(f"[bold red]sync init failed:[/] {exc}")
            raise typer.Exit(code=1) from exc
        created = "created" if result.bootstrapped else "already present"
        console.print(f"[green]Initialized sync.[/]")
        console.print(f"  Remote:  {result.remote_url}")
        console.print(f"  Branch:  {result.branch} ({created})")
        console.print(f"  Machine: {result.machine_id}")
        console.print("Next: `deeptutor sync push` to upload this machine's learning state.")

    @app.command("push")
    def push(
        prune_keep: int = typer.Option(
            20, "--prune-keep", min=0, help="Keep this many of THIS machine's snapshots."
        ),
        home: Path | None = typer.Option(None, "--home", help="Runtime workspace root."),
    ) -> None:
        """Snapshot the core learning state and push it to the remote."""
        from deeptutor.services.sync import SyncError
        from deeptutor.services.sync.staging import PushConflict

        service = _service(home)
        try:
            result = service.push(prune_keep=prune_keep)
        except PushConflict as exc:
            console.print(f"[bold red]Push conflict:[/] {exc}")
            if exc.commit:
                console.print(
                    f"Your snapshot is preserved in local commit [yellow]{exc.commit}[/]."
                )
            console.print("Re-run `deeptutor sync push` in a moment.")
            raise typer.Exit(code=1) from exc
        except SyncError as exc:
            console.print(f"[bold red]sync push failed:[/] {exc}")
            raise typer.Exit(code=1) from exc
        console.print(f"[green]Pushed snapshot[/] {result.snapshot_id}")
        console.print(
            f"  {result.files} files, {result.bytes:,} bytes -> commit {result.commit[:12]}"
        )
        if result.pruned:
            console.print(f"  Pruned {len(result.pruned)} old snapshot(s) of this machine.")

    @app.command("pull")
    def pull(
        list_snapshots: bool = typer.Option(
            False, "--list", help="List remote snapshots and exit."
        ),
        snapshot: str | None = typer.Option(
            None, "--snapshot", help="Pull this exact snapshot id (default: latest)."
        ),
        dry_run: bool = typer.Option(
            False, "--dry-run", help="Show what would happen; write nothing."
        ),
        force: bool = typer.Option(
            False,
            "--force",
            help="Pull even if the backend is running or local changes would be overwritten.",
        ),
        yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
        home: Path | None = typer.Option(None, "--home", help="Runtime workspace root."),
    ) -> None:
        """Restore the latest (or a chosen) snapshot from the remote."""
        from deeptutor.services.sync import SyncError
        from deeptutor.services.sync.service import (
            BackendRunningError,
            LocalChangesError,
            PullResult,
        )

        service = _service(home)

        def _run(run_force: bool):
            return service.pull(
                snapshot_id=snapshot,
                list_only=list_snapshots,
                dry_run=dry_run,
                force=run_force,
            )

        try:
            result = _run(force)
            if isinstance(result, list):  # --list
                if not result:
                    console.print("No snapshots on the remote yet.")
                    return
                console.print("[bold]Remote snapshots (newest first):[/]")
                for item in result:
                    console.print(
                        f"  {item.snapshot_id}  {item.created_at}  "
                        f"{item.file_count} files  {item.total_bytes:,} B  "
                        f"machine {item.machine_id[:8]}  "
                        f"v{item.deeptutor_version or '?'}"
                    )
                return
            assert isinstance(result, PullResult)
        except BackendRunningError as exc:
            console.print(f"[bold red]Refusing to pull:[/] {exc}")
            console.print(
                "A running backend keeps learning state in memory and would "
                "overwrite the restored files."
            )
            proceed = yes or typer.confirm("Stop the backend and pull anyway?", default=False)
            if not proceed:
                raise typer.Exit(code=1) from exc
            try:
                result = _run(run_force=True)
            except SyncError as retry_exc:
                console.print(f"[bold red]sync pull failed:[/] {retry_exc}")
                raise typer.Exit(code=1) from retry_exc
        except LocalChangesError as exc:
            console.print(f"[bold red]Refusing to pull:[/] {exc}")
            console.print(
                "Push your local changes first (`deeptutor sync push`), or pass "
                "--force to overwrite them (a pre-pull backup is kept)."
            )
            raise typer.Exit(code=1) from exc
        except SyncError as exc:
            console.print(f"[bold red]sync pull failed:[/] {exc}")
            raise typer.Exit(code=1) from exc

        assert isinstance(result, PullResult)
        verb = "Would restore" if result.dry_run else "Restored"
        console.print(f"[green]{verb} snapshot[/] {result.snapshot_id}")
        console.print(
            f"  from machine {result.machine_id[:8]}, created {result.created_at}"
        )
        console.print(f"  {result.restored or result.files} files, {result.bytes:,} bytes")
        if result.backup is not None:
            console.print(f"  Backup of previous state: {result.backup}")
        if result.local_only:
            console.print(
                f"  [yellow]{len(result.local_only)} local file(s) not in the snapshot "
                f"(kept, not deleted):[/]"
            )
            for relpath in result.local_only[:5]:
                console.print(f"    {relpath}")
            if len(result.local_only) > 5:
                console.print(f"    … +{len(result.local_only) - 5} more")

    @app.command("status")
    def status(
        offline: bool = typer.Option(
            False, "--offline", help="Skip the remote check (no network)."
        ),
        home: Path | None = typer.Option(None, "--home", help="Runtime workspace root."),
    ) -> None:
        """Show sync configuration, remote state, and local drift."""
        from deeptutor.services.sync import SyncError

        service = _service(home)
        try:
            snapshot = service.status(offline=offline)
        except SyncError as exc:
            console.print(f"[bold red]sync status failed:[/] {exc}")
            raise typer.Exit(code=1) from exc

        if not snapshot.initialized:
            console.print(
                "Sync is not configured on this machine. "
                "Run: deeptutor sync init --repo <git-url>"
            )
            return

        console.print(f"Remote:  {snapshot.remote_url} (branch {snapshot.branch})")
        console.print(f"Machine: {snapshot.machine_id or '(not created yet)'}")
        console.print(f"Staging: {'ready' if snapshot.staging_ready else 'missing'}")
        if snapshot.remote_error:
            console.print(f"Remote:  [red]unreachable[/] ({snapshot.remote_error})")
        elif offline:
            console.print("Remote:  check skipped (--offline)")
        elif snapshot.remote_head:
            console.print(f"Remote:  {snapshot.remote_head[:12]}")
        else:
            console.print("Remote:  branch has no snapshots yet")

        for label, record in (("Last push", snapshot.last_push), ("Last pull", snapshot.last_pull)):
            if record:
                console.print(
                    f"{label}:  {record.get('snapshot_id')} at {record.get('at')}"
                )
            else:
                console.print(f"{label}:  never")

        console.print(
            f"Local:   {snapshot.local_files} synced file(s), "
            f"{snapshot.local_bytes:,} bytes — {snapshot.drift}"
        )
        if snapshot.changed_files:
            for relpath in snapshot.changed_files[:5]:
                console.print(f"  {relpath}")
            if len(snapshot.changed_files) > 5:
                console.print(f"  … +{len(snapshot.changed_files) - 5} more")


__all__ = ["register"]
