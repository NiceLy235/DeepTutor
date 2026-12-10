"""The sync allowlist: exactly which files may leave this machine.

Sync is built around an *allowlist*, not a blacklist: a file is synced only
when a ``StoreSpec`` anchor explicitly claims it.  Anything new that later
appears under ``data/`` — a settings file with tokens, a cache, a database
of chat history — is excluded by default and must be added here on purpose.

The specs describe core learning state only (~1-2 MB): journal, mastery
progress, reading materials' annotations, memory traces, notebooks, personas,
books, and suggestion starters.  Derived bulk (uploaded documents, rendered
pages, extracted units) is deliberately left behind — it can be re-imported
or regenerated, and syncing it would balloon the remote repository.
"""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
from typing import Iterator

from deeptutor.services.path_service import PathService

#: When True, also sync the per-material extracted ``units/`` text of reading
#: materials.  Off by default: units are derived from the uploaded source and
#: can be large; annotations and positions carry the user's progress.
INCLUDE_READING_UNITS = False

#: Basename patterns never synced regardless of store.  Locks are transient,
#: and ``-wal``/``-shm``/``-journal`` sidecars are meaningless — and dangerous —
#: without the exact main-file bytes they were created against.
_GLOBAL_EXCLUDE_BASENAMES = ("*.lock", "*-wal", "*-shm", "*-journal")

#: Reading-store directories that hold derived bulk or in-flight writes.
_READING_EXCLUDED = (
    "*/raw/**",
    "*/media/**",
    "*/render/**",
    "*/assets/**",
    "*/units/**",
    "*/revisions/**",
    ".*.staging/**",
    ".*.backup/**",
    ".*.deleting/**",
)

_READING_UNITS_INCLUDE = ("*/units/**",)


def _match_any(relpath: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(relpath, pattern) for pattern in patterns)


@dataclass(frozen=True)
class StoreSpec:
    """One synced store: an anchor directory plus pattern rules.

    ``anchor`` is a directory relative to the data root (``data/``).  Files
    under it are collected when they match ``include`` (empty include = the
    whole tree), do not match ``exclude``, and pass the global basename
    exclusions.  ``sqlite`` marks files that must be copied through
    :func:`sqlite3.Connection.backup` instead of a byte copy.
    """

    key: str
    anchor: tuple[str, ...]
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    sqlite: tuple[str, ...] = ()

    def root(self, paths: PathService) -> Path:
        return paths.workspace_root.joinpath(*self.anchor)

    def allows(self, relpath: str) -> bool:
        if self.include and not _match_any(relpath, self.include):
            return False
        return not _match_any(relpath, self.exclude)


SYNC_STORES: tuple[StoreSpec, ...] = (
    StoreSpec(
        key="learning_journal",
        anchor=("learning_journal",),
        include=("journal.json",),
        exclude=("journal.lock",),
    ),
    StoreSpec(
        key="learning",
        anchor=("user", "workspace", "learning"),
        include=("mastery/mastery.sqlite3",),
        sqlite=("mastery/mastery.sqlite3",),
    ),
    StoreSpec(
        key="reading",
        anchor=("user", "workspace", "reading"),
        include=(
            "_catalog.sqlite3",
            "*/manifest.json",
            "*/outline.json",
            "*/unit_refs.json",
            "*/annotations.json",
            "*/position.json",
            "*/annotations/**",
            "*/positions/**",
            "*/bookmarks/**",
        ),
        exclude=_READING_EXCLUDED,
        sqlite=("_catalog.sqlite3",),
    ),
    StoreSpec(key="memory", anchor=("memory",)),
    StoreSpec(key="notebook", anchor=("user", "workspace", "notebook")),
    StoreSpec(key="personas", anchor=("user", "workspace", "personas")),
    StoreSpec(key="book", anchor=("user", "workspace", "book")),
    StoreSpec(key="suggestions", anchor=("user", "workspace", "suggestions")),
)

STORES_BY_KEY: dict[str, StoreSpec] = {spec.key: spec for spec in SYNC_STORES}


@dataclass(frozen=True)
class CollectedFile:
    """One file eligible for sync, with its identity in the snapshot tree."""

    store: str
    path: Path
    relpath: str  # posix, relative to the data root; the snapshot tree key
    is_sqlite: bool


def _iter_store_files(spec: StoreSpec, paths: PathService) -> Iterator[CollectedFile]:
    root = spec.root(paths)
    if not root.is_dir():
        # A machine that never opened, say, the reader simply has no reading
        # state; a missing store is skipped, never an error.
        return
    data_root = paths.workspace_root
    for dirpath, dirnames, filenames in os.walk(root):
        # Never descend into symlinked directories: their content lives
        # outside the store's own tree.
        dirnames[:] = sorted(
            name for name in dirnames if not (Path(dirpath) / name).is_symlink()
        )
        for filename in sorted(filenames):
            absolute = Path(dirpath) / filename
            if absolute.is_symlink():
                continue
            if any(fnmatch.fnmatchcase(filename, pattern) for pattern in _GLOBAL_EXCLUDE_BASENAMES):
                continue
            relpath = absolute.relative_to(data_root).as_posix()
            store_rel = absolute.relative_to(root).as_posix()
            if not spec.allows(store_rel):
                continue
            yield CollectedFile(
                store=spec.key,
                path=absolute,
                relpath=relpath,
                is_sqlite=_match_any(store_rel, spec.sqlite),
            )


def collect_files(
    paths: PathService, *, include_reading_units: bool | None = None
) -> list[CollectedFile]:
    """Enumerate every allowlisted file that currently exists.

    The result is sorted by snapshot relpath so manifests and commits are
    deterministic across machines.
    """

    if include_reading_units is None:
        include_reading_units = INCLUDE_READING_UNITS
    collected: list[CollectedFile] = []
    for spec in SYNC_STORES:
        if spec.key == "reading" and include_reading_units:
            spec = StoreSpec(
                key=spec.key,
                anchor=spec.anchor,
                include=spec.include + _READING_UNITS_INCLUDE,
                exclude=tuple(
                    pattern
                    for pattern in spec.exclude
                    if pattern not in _READING_UNITS_INCLUDE
                ),
                sqlite=spec.sqlite,
            )
        collected.extend(_iter_store_files(spec, paths))
    return sorted(collected, key=lambda item: item.relpath)


__all__ = [
    "INCLUDE_READING_UNITS",
    "SYNC_STORES",
    "STORES_BY_KEY",
    "CollectedFile",
    "StoreSpec",
    "collect_files",
]
