"""Completeness and exclusion tests for the sync allowlist."""

from __future__ import annotations

import fnmatch

from deeptutor.services.sync import allowlist
from deeptutor.services.sync.allowlist import collect_files

#: Files that must NEVER appear in a snapshot.  Secrets (auth.json,
#: model_catalog.json, integrations.json, data/system/) are the hard security
#: boundary; the rest is bulk that would bloat the remote repository.
FORBIDDEN_SUBSTRINGS = (
    "settings/auth.json",
    "model_catalog.json",
    "integrations.json",
    "system/",
    "chat_history.db",
    "knowledge_bases/",
    "parse_cache/",
    "logs/",
    ".sync/",
    "raw/",
    "media/",
    "render/",
    "assets/",
    "units/",
    "revisions/",
    ".legacy/",
)

FORBIDDEN_BASENAME_PATTERNS = ("*.lock", "*-wal", "*-shm", "*-journal")


def _relpaths(paths) -> list[str]:
    return [item.relpath for item in collect_files(paths)]


def test_collects_expected_learning_state(seed_learning, runtime_paths):
    relpaths = _relpaths(runtime_paths)
    expected = [
        "learning_journal/journal.json",
        "memory/L2-summary.md",
        "memory/trace/session.jsonl",
        "user/workspace/learning/mastery/mastery.sqlite3",
        "user/workspace/notebook/nb1.json",
        "user/workspace/personas/teacher/profile.md",
        "user/workspace/reading/_catalog.sqlite3",
        "user/workspace/reading/abc123content/annotations/m1.json",
        "user/workspace/reading/abc123content/manifest.json",
        "user/workspace/reading/abc123content/outline.json",
        "user/workspace/reading/abc123content/unit_refs.json",
        "user/workspace/suggestions/starters.json",
    ]
    assert relpaths == expected


def test_never_collects_secrets_or_bulk(seed_learning, runtime_paths):
    relpaths = _relpaths(runtime_paths)
    for relpath in relpaths:
        for fragment in FORBIDDEN_SUBSTRINGS:
            assert fragment not in relpath, f"forbidden {fragment!r} in {relpath!r}"
        for pattern in FORBIDDEN_BASENAME_PATTERNS:
            basename = relpath.rsplit("/", 1)[-1]
            assert not fnmatch.fnmatchcase(basename, pattern), relpath


def test_missing_stores_are_skipped(runtime_paths):
    assert _relpaths(runtime_paths) == []


def test_sqlite_files_flagged(seed_learning, runtime_paths):
    sqlite_paths = {item.relpath for item in collect_files(runtime_paths) if item.is_sqlite}
    assert sqlite_paths == {
        "user/workspace/learning/mastery/mastery.sqlite3",
        "user/workspace/reading/_catalog.sqlite3",
    }


def test_reading_units_switch(seed_learning, runtime_paths, monkeypatch):
    without_units = _relpaths(runtime_paths)
    assert not any("/units/" in path for path in without_units)

    monkeypatch.setattr(allowlist, "INCLUDE_READING_UNITS", True)
    with_units = _relpaths(runtime_paths)
    assert "user/workspace/reading/abc123content/units/0001.txt" in with_units
    # Explicit argument wins over the module flag.
    explicit = [item.relpath for item in collect_files(runtime_paths, include_reading_units=False)]
    assert not any("/units/" in path for path in explicit)


def test_wal_sidecars_and_locks_never_collected(runtime_paths):
    data = runtime_paths.workspace_root
    for relative in (
        "user/workspace/learning/mastery/mastery.sqlite3-wal",
        "user/workspace/learning/mastery/mastery.sqlite3-shm",
        "user/workspace/learning/mastery/.mastery-v2-migration.lock",
        "learning_journal/journal.lock",
    ):
        target = data / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
    # Anchor file must exist so the store is not skipped wholesale.
    journal = data / "learning_journal/journal.json"
    journal.write_text("{}", encoding="utf-8")

    relpaths = _relpaths(runtime_paths)
    assert "learning_journal/journal.json" in relpaths
    assert not any(name.endswith(("-wal", "-shm", ".lock")) for name in relpaths)


def test_symlinks_are_skipped(runtime_paths):
    data = runtime_paths.workspace_root
    real = data / "memory/real.json"
    real.parent.mkdir(parents=True, exist_ok=True)
    real.write_text("{}", encoding="utf-8")
    (data / "memory/link.json").symlink_to(real)
    outside = data / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (data / "memory/dirlink").symlink_to(data / "user")

    relpaths = _relpaths(runtime_paths)
    assert "memory/real.json" in relpaths
    assert "memory/link.json" not in relpaths
    assert not any(path.startswith("memory/dirlink/") for path in relpaths)


def test_staging_leftovers_excluded(runtime_paths):
    data = runtime_paths.workspace_root
    staging = data / "user/workspace/reading/.abc.staging/manifest.json"
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.write_text("{}", encoding="utf-8")
    # The reading store only includes specific names, so nothing matches
    # anyway; keep the invariant pinned in case includes are widened.
    assert not any(".staging/" in path for path in _relpaths(runtime_paths))


def test_every_store_anchor_is_relative():
    for spec in allowlist.SYNC_STORES:
        assert spec.anchor, spec.key
        assert not spec.anchor[0].startswith("/")
        assert ".." not in spec.anchor, spec.key
