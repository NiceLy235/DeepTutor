"""Learning-data sync (``deeptutor sync``).

Manual, append-only snapshots of the core learning state to a dedicated
orphan branch of a user-owned git remote, so another machine can pull and
continue where this one left off.  See ``docs-for-dev/DATA_SYNCING.md``.

All exports resolve lazily: the CLI imports this package for ``--help`` and
must not pay for git/sqlite wiring it will not use.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_SYNC_BRANCH",
    "SYNC_STORES",
    "SyncConfig",
    "SyncError",
    "SyncNotInitialized",
    "SyncService",
]

_LAZY = {
    "DEFAULT_SYNC_BRANCH": ("deeptutor.services.sync.config", "DEFAULT_SYNC_BRANCH"),
    "SyncConfig": ("deeptutor.services.sync.config", "SyncConfig"),
    "SyncError": ("deeptutor.services.sync.config", "SyncError"),
    "SyncNotInitialized": ("deeptutor.services.sync.config", "SyncNotInitialized"),
    "SYNC_STORES": ("deeptutor.services.sync.allowlist", "SYNC_STORES"),
    "SyncService": ("deeptutor.services.sync.service", "SyncService"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    from importlib import import_module

    return getattr(import_module(module_name), attribute)
