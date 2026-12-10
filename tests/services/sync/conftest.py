"""Shared fixtures for the sync test-suite.

Every fixture is hermetic: data roots live under ``tmp_path`` and remotes are
local bare repositories exercised over the filesystem, so the tests never
touch the network or the developer's real ``data/`` tree.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess

import pytest

from deeptutor.services.path_service import PathService

#: Commit identity for git plumbing run by the fixtures themselves.
_SEED_ENV = {**os.environ, "GIT_AUTHOR_NAME": "seed", "GIT_AUTHOR_EMAIL": "seed@example.com"}


def run_git(*args: str | Path, cwd: Path | None = None, env: dict | None = None) -> str:
    completed = subprocess.run(
        ["git", *[str(a) for a in args]],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        env=env or os.environ,
        timeout=60,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"git {' '.join(str(a) for a in args)} failed "
            f"({completed.returncode}):\n{completed.stderr}"
        )
    return completed.stdout.strip()


@pytest.fixture
def runtime_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / "data").mkdir(parents=True)
    return home


@pytest.fixture
def runtime_paths(runtime_home: Path) -> PathService:
    """A PathService rooted at a scratch ``<home>/data``."""

    return PathService(workspace_root=runtime_home / "data")


@pytest.fixture
def empty_remote(tmp_path: Path) -> Path:
    """A bare repository with zero commits (bootstrap exercise)."""

    remote = tmp_path / "empty-remote.git"
    run_git("init", "--bare", "-b", "main", remote)
    return remote


@pytest.fixture
def bare_remote(tmp_path: Path) -> Path:
    """A bare repository whose ``main`` already has content.

    The sync code must never move ``main``; the seeded commit lets tests
    assert exactly that.
    """

    remote = tmp_path / "remote.git"
    run_git("init", "--bare", "-b", "main", remote)
    seed = tmp_path / "seed-clone"
    seed.mkdir()
    run_git("init", "-b", "main", cwd=seed)
    (seed / "README.md").write_text("training memories\n", encoding="utf-8")
    run_git("add", "-A", cwd=seed)
    run_git(
        "-c",
        "user.name=seed",
        "-c",
        "user.email=seed@example.com",
        "commit",
        "-m",
        "seed main",
        cwd=seed,
        env=_SEED_ENV,
    )
    run_git("push", remote, "main", cwd=seed)
    return remote


@pytest.fixture
def remote_url(bare_remote: Path) -> str:
    return str(bare_remote)


def write_mastery_db(path: Path, *, rows: int = 3) -> None:
    """Create a mastery sqlite database with the expected schema shape."""

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE mastery_paths (id INTEGER PRIMARY KEY, name TEXT)")
        conn.executemany(
            "INSERT INTO mastery_paths (name) VALUES (?)",
            [(f"path-{index}",) for index in range(rows)],
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def seed_learning(runtime_paths: PathService) -> dict[str, Path]:
    """Populate the allowlist stores with representative content.

    Includes the shapes that historically break naive copies: a mastery
    database with un-checkpointed WAL content, a stale ``-shm`` sidecar, a
    lock file that must never be synced, and secret files that sit right
    next to synced settings.
    """

    data = runtime_paths.workspace_root

    journal = data / "learning_journal" / "journal.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(
        json.dumps({"version": 1, "entries": [{"id": "e1", "kind": "note"}]}),
        encoding="utf-8",
    )
    (data / "learning_journal" / "journal.lock").write_text("", encoding="utf-8")

    write_mastery_db(data / "user/workspace/learning/mastery/mastery.sqlite3", rows=3)
    (data / "user/workspace/learning/mastery/.mastery-v2-migration.lock").write_text(
        "", encoding="utf-8"
    )
    legacy = data / "user/workspace/learning/mastery/.legacy/old.json"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("{}", encoding="utf-8")

    reading = data / "user/workspace/reading"
    material = reading / "abc123content"
    material.mkdir(parents=True)
    (material / "manifest.json").write_text('{"material_id": "m1"}', encoding="utf-8")
    (material / "outline.json").write_text("[]", encoding="utf-8")
    (material / "unit_refs.json").write_text("[]", encoding="utf-8")
    annotations = material / "annotations/m1.json"
    annotations.parent.mkdir(parents=True)
    annotations.write_text("[]", encoding="utf-8")
    raw = material / "raw/source.pdf"
    raw.parent.mkdir(parents=True)
    raw.write_text(b"%PDF-fake", encoding="latin-1")
    units = material / "units/0001.txt"
    units.parent.mkdir(parents=True)
    units.write_text("unit text", encoding="utf-8")
    write_mastery_db(reading / "_catalog.sqlite3", rows=0)
    conn = sqlite3.connect(reading / "_catalog.sqlite3")
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS materials (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO materials (id) VALUES ('m1')")
        conn.commit()
    finally:
        conn.close()

    for relative, text in {
        "memory/trace/session.jsonl": '{"event": "trace"}\n',
        "memory/L2-summary.md": "# summary\n",
        "user/workspace/notebook/nb1.json": '{"title": "nb"}',
        "user/workspace/personas/teacher/profile.md": "# teacher\n",
        "user/workspace/suggestions/starters.json": "[]",
    }.items():
        target = data / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    secrets = runtime_paths.get_settings_dir()
    secrets.mkdir(parents=True, exist_ok=True)
    (secrets / "auth.json").write_text('{"token": "secret"}', encoding="utf-8")
    (secrets / "model_catalog.json").write_text('{"models": []}', encoding="utf-8")
    (secrets / "integrations.json").write_text("{}", encoding="utf-8")
    (data / "user/chat_history.db").write_bytes(b"would-be-huge")
    (data / "system/state.json").parent.mkdir(parents=True, exist_ok=True)
    (data / "system/state.json").write_text("{}", encoding="utf-8")

    return {"journal": journal}
