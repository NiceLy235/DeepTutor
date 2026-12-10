"""The staging clone under ``data/.sync/repo``.

The staging clone is a plain git repository that mirrors exactly one branch
of the remote: ``deeptutor-sync``.  It is created with ``git init`` plus a
narrow refspec — never ``git clone`` — so main (and anything else living in
the shared memories repository) is never fetched, checked out, or pushed.
That isolation is the whole point of the orphan-branch layout: OpenClaw and
other automation can keep using ``main`` without ever colliding with sync.

Repo-local configuration pins everything that could differ between
machines: identity, no CRLF translation (it would break hash verification),
no commit signing, and ``.gitattributes`` with ``* -text`` for the same
reason at the blob level.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from deeptutor.services.path_service import PathService
from deeptutor.services.sync.config import SyncConfig, SyncError
from deeptutor.services.sync.git_backend import GitError, GitRunner, _classify

#: Written into every staging worktree; ``-text`` disables git's newline
#: translation for every path so blobs stay byte-identical everywhere.
_GITATTRIBUTES = "* -text\n"

_PUSH_CONFLICT_MARKERS = ("! [rejected]", "[remote rejected]")


class StagingError(SyncError):
    """The staging clone could not be prepared or updated."""


class PushConflict(StagingError):
    """A push lost the race with another machine and rebasing did not help.

    Carries the local commit sha so the CLI can tell the user exactly which
    commit holds their snapshot even though it never reached the remote.
    """

    def __init__(self, message: str, *, commit: str | None = None) -> None:
        super().__init__(message)
        self.commit = commit


@dataclass(frozen=True)
class StagingPaths:
    root: Path
    repo: Path
    lock: Path
    backups: Path


def staging_paths(paths: PathService) -> StagingPaths:
    root = paths.workspace_root / ".sync"
    return StagingPaths(
        root=root,
        repo=root / "repo",
        lock=root / "sync.lock",
        backups=root / "backups",
    )


def _is_repo(repo: Path) -> bool:
    git_dir = repo / ".git"
    return git_dir.exists() and (git_dir.is_dir() or git_dir.is_file())


def prepare_staging(paths: PathService, config: SyncConfig, runner: GitRunner) -> Path:
    """Create (or repair) the staging clone locally — no network.

    Idempotent: safe to call before every push and pull.
    """

    staging = staging_paths(paths)
    staging.root.mkdir(parents=True, mode=0o700, exist_ok=True)
    repo = staging.repo
    if not _is_repo(repo):
        if repo.exists():
            raise StagingError(
                f"{repo} exists but is not a git repository; move it aside or delete it."
            )
        repo.mkdir(parents=True)
        runner.run(["init", str(repo)])
    configure_repo(repo, config, runner)
    return repo


def _ensure_gitattributes(repo: Path) -> None:
    gitattributes = repo / ".gitattributes"
    if not gitattributes.exists() or gitattributes.read_text(encoding="utf-8") != _GITATTRIBUTES:
        gitattributes.write_text(_GITATTRIBUTES, encoding="utf-8", newline="\n")


def configure_repo(repo: Path, config: SyncConfig, runner: GitRunner) -> None:
    branch = config.branch
    settings = {
        "remote.origin.url": config.remote_url,
        # Narrow refspecs: fetch/push the sync branch only, never main.
        "remote.origin.fetch": f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
        "remote.origin.push": f"refs/heads/{branch}:refs/heads/{branch}",
        "user.name": "deeptutor-sync",
        "user.email": "deeptutor-sync@localhost",
        # Byte-exact trees across machines.
        "core.autocrlf": "false",
        "core.fileMode": "false",
        # A user-level signing key that is missing on this machine would
        # fail commits created by rebase; sync commits carry no identity.
        "commit.gpgsign": "false",
    }
    for key, value in settings.items():
        runner.run(["-C", str(repo), "config", key, value])
    _ensure_gitattributes(repo)


def bootstrap_orphan_branch(repo: Path, runner: GitRunner, branch: str) -> bool:
    """Create the sync branch on the remote as an empty orphan branch.

    Returns False when the remote already gained the branch while we were
    bootstrapping (another machine won the race) — the caller just
    refreshes.  Uses plumbing (``mktree`` + ``commit-tree``) so no worktree
    state and no default branch is ever involved.
    """

    empty_tree = runner.run(["-C", str(repo), "mktree"], input_text="").stdout.strip()
    commit = runner.run(
        ["-C", str(repo), "commit-tree", empty_tree, "-m", "deeptutor sync: bootstrap"],
        input_text="",
    ).stdout.strip()
    runner.run(["-C", str(repo), "update-ref", f"refs/heads/{branch}", commit])
    push = runner.run(
        ["-C", str(repo), "push", "origin", f"refs/heads/{branch}:refs/heads/{branch}"],
        check=False,
    )
    if push.returncode == 0:
        # Put the worktree on the branch so the very first snapshot write
        # starts from the branch, not from an unborn default HEAD.
        runner.run(["-C", str(repo), "checkout", "-f", branch])
        return True
    combined = (push.stderr or "") + (push.stdout or "")
    if any(marker in combined for marker in _PUSH_CONFLICT_MARKERS):
        # Someone else created the branch between our fetch and this push.
        return False
    raise GitError(
        f"bootstrapping {branch} failed: {(push.stderr or combined).strip()}",
        kind=_classify(combined),
        returncode=push.returncode,
        stderr=push.stderr,
    )


def _fetch(repo: Path, runner: GitRunner, branch: str) -> bool:
    """Fetch the sync branch. Returns True when it exists on the remote."""

    fetch = runner.run(
        [
            "-C",
            str(repo),
            "fetch",
            "origin",
            f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
        ],
        check=False,
    )
    if fetch.returncode == 0:
        return True
    stderr = fetch.stderr or ""
    if "couldn't find remote ref" in stderr or "did not match" in stderr.lower():
        return False
    raise GitError(
        f"git fetch failed: {stderr.strip()}",
        kind=_classify(stderr),
        returncode=fetch.returncode,
        stderr=stderr,
    )


def refresh_mirror(repo: Path, runner: GitRunner, branch: str) -> str | None:
    """Hard-reset the staging worktree to the remote branch head.

    Returns the remote head sha, or ``None`` when the remote does not have
    the branch yet.  Network failures raise: every decision after this call
    must be made against fresh data, never a stale ref.
    """

    if not _fetch(repo, runner, branch):
        return None
    remote_ref = f"refs/remotes/origin/{branch}"
    head = runner.run(
        ["-C", str(repo), "rev-parse", "--verify", remote_ref], check=False
    )
    remote_sha = head.stdout.strip() if head.returncode == 0 else ""
    if not remote_sha:
        return None
    runner.run(["-C", str(repo), "checkout", "-f", "-B", branch, remote_sha])
    runner.run(["-C", str(repo), "clean", "-fd"])
    return remote_sha


def commit_and_push(repo: Path, runner: GitRunner, branch: str, message: str) -> str:
    """Commit the worktree and push, rebasing through concurrent pushes.

    Returns the pushed commit sha.  Raises :class:`PushConflict` when a
    concurrent push keeps winning (rebasing failed or retries ran out) —
    the local commit is intact and its sha rides on the exception.
    """

    _ensure_gitattributes(repo)
    runner.run(["-C", str(repo), "add", "-A"])
    status = runner.run(["-C", str(repo), "status", "--porcelain"], check=False)
    if status.stdout.strip():
        runner.run(["-C", str(repo), "commit", "-m", message])
    head = runner.run(["-C", str(repo), "rev-parse", "HEAD"])
    commit = head.stdout.strip()

    for attempt in range(3):
        push = runner.run(
            ["-C", str(repo), "push", "origin", f"refs/heads/{branch}:refs/heads/{branch}"],
            check=False,
        )
        if push.returncode == 0:
            return runner.run(["-C", str(repo), "rev-parse", "HEAD"]).stdout.strip()
        combined = (push.stderr or "") + (push.stdout or "")
        rejected = any(marker in combined for marker in _PUSH_CONFLICT_MARKERS)
        if not rejected:
            raise GitError(
                f"git push failed: {(push.stderr or combined).strip()}",
                kind=_classify(combined),
                returncode=push.returncode,
                stderr=push.stderr,
            )
        # Lost the race: absorb the other machine's commits, then retry.
        _fetch(repo, runner, branch)
        rebase = runner.run(
            ["-C", str(repo), "rebase", f"refs/remotes/origin/{branch}"], check=False
        )
        if rebase.returncode != 0:
            runner.run(["-C", str(repo), "rebase", "--abort"], check=False)
            raise PushConflict(
                "another machine pushed conflicting snapshot content; "
                "rebasing the staging clone onto it failed",
                commit=commit,
            )
    raise PushConflict(
        "another machine kept pushing while this snapshot was being pushed; "
        "gave up after three attempts",
        commit=commit,
    )


def remote_head(repo: Path, runner: GitRunner, branch: str) -> str | None:
    """The remote branch head via ``git ls-remote`` (no ref updates)."""

    completed = runner.run(
        ["-C", str(repo), "ls-remote", "origin", f"refs/heads/{branch}"], check=False
    )
    if completed.returncode != 0:
        combined = (completed.stderr or "") + (completed.stdout or "")
        raise GitError(
            f"git ls-remote failed: {combined.strip()}",
            kind=_classify(combined),
            returncode=completed.returncode,
            stderr=completed.stderr,
        )
    for line in completed.stdout.splitlines():
        sha, _, ref = line.partition("\t")
        if ref.strip() == f"refs/heads/{branch}" and sha.strip():
            return sha.strip()
    return None


__all__ = [
    "PushConflict",
    "StagingError",
    "StagingPaths",
    "bootstrap_orphan_branch",
    "commit_and_push",
    "configure_repo",
    "prepare_staging",
    "refresh_mirror",
    "remote_head",
    "staging_paths",
]
