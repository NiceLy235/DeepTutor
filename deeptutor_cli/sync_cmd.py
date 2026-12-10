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


__all__ = ["register"]
