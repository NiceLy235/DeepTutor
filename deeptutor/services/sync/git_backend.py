"""Subprocess plumbing for git, with classified failures.

Every git invocation goes through :class:`GitRunner`: argv lists only (never
a shell string), a hard timeout, and ``GIT_TERMINAL_PROMPT=0`` so a missing
credential fails fast instead of hanging an unattended command.  Failures
surface as :class:`GitError` with a coarse ``kind`` the CLI can turn into
actionable advice (fix credentials, check network, …).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from deeptutor.services.sync.config import SyncError

#: Wall-clock ceiling for a single git command.  Sync pushes are small (a few
#: MB); anything longer than this is a stalled network, not a big transfer.
GIT_TIMEOUT_SECONDS = 180

#: Environment override that points sync at a specific git binary; used by
#: tests and by installs where git is present but not on PATH.
GIT_BIN_ENV = "DEEPTUTOR_SYNC_GIT"

_KIND_AUTH = (
    "authentication failed",
    "could not read username",
    "terminal prompts disabled",
    "invalid username or password",
    "permission denied",
    "publickey",
    "access denied",
    "403",
)
_KIND_NETWORK = (
    "could not resolve host",
    "connection timed out",
    "connection refused",
    "network is unreachable",
    "failed to connect",
    "connection reset",
    "ssl",
    "proxy",
)
_KIND_NOT_FOUND = (
    "not found",
    "does not exist",
    "does not appear to be a git repository",
    "no such file or directory",
)
_KIND_NON_FAST_FORWARD = ("non-fast-forward", "fetch first", "stale info")


class GitError(SyncError):
    """A git command failed or could not run.

    ``kind`` is one of ``missing`` (no git binary), ``auth``, ``network``,
    ``not_found``, ``non_fast_forward``, ``timeout``, or ``other``.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: str = "other",
        returncode: int | None = None,
        stderr: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.returncode = returncode
        self.stderr = stderr


def _classify(output: str) -> str:
    lowered = output.lower()
    # Order matters: a private GitHub repository without credentials reports
    # "Repository not found" over HTTPS, but the tell-tale credential prompt
    # failure is also present — that is an auth problem, so auth wins.
    for pattern in _KIND_AUTH:
        if pattern in lowered:
            return "auth"
    for pattern in _KIND_NETWORK:
        if pattern in lowered:
            return "network"
    for pattern in _KIND_NOT_FOUND:
        if pattern in lowered:
            return "not_found"
    for pattern in _KIND_NON_FAST_FORWARD:
        if pattern in lowered:
            return "non_fast_forward"
    return "other"


def find_git() -> str:
    """Locate the git binary, honoring ``DEEPTUTOR_SYNC_GIT``."""

    override = os.environ.get(GIT_BIN_ENV, "").strip()
    if override:
        return override
    found = shutil.which("git")
    if not found:
        raise GitError(
            "The git executable was not found on PATH. Install git, or point "
            f"{GIT_BIN_ENV} at a git binary.",
            kind="missing",
        )
    return found


class GitRunner:
    """Run git commands as argv lists, never through a shell."""

    def __init__(self, git_bin: str | None = None, timeout: float = GIT_TIMEOUT_SECONDS):
        self.git_bin = git_bin if git_bin is not None else find_git()
        self.timeout = timeout

    def run(
        self,
        args: list[str],
        *,
        cwd: Path | str | None = None,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise GitError("git arguments must be a list of strings", kind="other")
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            completed = subprocess.run(  # nosec B603 — fixed argv list, no shell
                [self.git_bin, *args],
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                input=input_text,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitError(
                f"git {' '.join(args)} timed out after {self.timeout:.0f}s",
                kind="timeout",
            ) from exc
        except FileNotFoundError as exc:
            raise GitError(
                f"git executable not found: {self.git_bin}", kind="missing"
            ) from exc
        except PermissionError as exc:
            raise GitError(
                f"git executable is not runnable: {self.git_bin} ({exc})", kind="missing"
            ) from exc
        if check and completed.returncode != 0:
            combined = (completed.stderr or "") + (completed.stdout or "")
            message = (completed.stderr or combined or "git failed").strip()
            raise GitError(
                f"git {' '.join(args)} failed (exit {completed.returncode}): {message}",
                kind=_classify(combined),
                returncode=completed.returncode,
                stderr=completed.stderr,
            )
        return completed


__all__ = [
    "GIT_BIN_ENV",
    "GIT_TIMEOUT_SECONDS",
    "GitError",
    "GitRunner",
    "find_git",
]
