"""Tests for snapshot manifests, ordering, and path safety."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from deeptutor.services.sync.snapshot import (
    ManifestFile,
    SnapshotError,
    SnapshotManifest,
    UnsafeTargetError,
    list_snapshots,
    load_manifest,
    new_snapshot_id,
    safe_target,
    save_manifest,
    valid_snapshot_id,
)


def _manifest(snapshot_id: str, created_at: str, *, machine: str = "m1") -> SnapshotManifest:
    return SnapshotManifest(
        snapshot_id=snapshot_id,
        machine_id=machine,
        created_at=created_at,
        deeptutor_version="1.7.5",
        files=[
            ManifestFile(relpath="learning_journal/journal.json", sha256="a" * 64, size=10),
            ManifestFile(
                relpath="user/workspace/learning/mastery/mastery.sqlite3",
                sha256="b" * 64,
                size=2048,
                sqlite=True,
            ),
        ],
    )


def test_manifest_round_trip(tmp_path: Path) -> None:
    manifest = _manifest("20261210-114512-a1b2c3d4", "2026-12-10T11:45:12+00:00")
    save_manifest(tmp_path, manifest)
    loaded = load_manifest(tmp_path, "20261210-114512-a1b2c3d4")
    assert loaded == manifest
    assert loaded.files[1].sqlite is True
    assert loaded.files[0].sqlite is False


def test_load_missing_snapshot(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError):
        load_manifest(tmp_path, "20261210-000000-aaaaaaaa")


def test_load_rejects_version_mismatch(tmp_path: Path) -> None:
    manifest = _manifest("20261210-114512-a1b2c3d4", "2026-12-10T11:45:12+00:00")
    path = save_manifest(tmp_path, manifest)
    payload = path.read_text(encoding="utf-8").replace('"version": 1', '"version": 99')
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(SnapshotError, match="version"):
        load_manifest(tmp_path, "20261210-114512-a1b2c3d4")


def test_load_rejects_id_mismatch(tmp_path: Path) -> None:
    # Write a manifest whose payload claims a different id than its directory.
    manifest = _manifest("20261210-114513-a1b2c3d4", "2026-12-10T11:45:12+00:00")
    path = tmp_path / "deeptutor/snapshots/20261210-114512-a1b2c3d4/manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        __import__("json").dumps(manifest.to_payload()), encoding="utf-8"
    )
    with pytest.raises(SnapshotError, match="does not match"):
        load_manifest(tmp_path, "20261210-114512-a1b2c3d4")


def test_load_rejects_bad_relpath_or_hash(tmp_path: Path) -> None:
    for mutate in (
        {"relpath": ""},
        {"relpath": "../escape.json"},
        {"sha256": "zz"},
        {"sha256": 42},
        {"size": -1},
    ):
        manifest = _manifest("20261210-114512-a1b2c3d4", "2026-12-10T11:45:12+00:00")
        entry = manifest.files[0]
        manifest.files[0] = ManifestFile(
            relpath=mutate.get("relpath", entry.relpath),
            sha256=mutate.get("sha256", entry.sha256),
            size=mutate.get("size", entry.size),
        )
        save_manifest(tmp_path, manifest)
        with pytest.raises(SnapshotError):
            load_manifest(tmp_path, "20261210-114512-a1b2c3d4")
        # Clean the snapshot dir between mutations.
        import shutil

        shutil.rmtree(tmp_path / "deeptutor")


def test_list_snapshots_orders_newest_first(tmp_path: Path) -> None:
    base = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
    for index in range(3):
        moment = base + timedelta(minutes=index)
        save_manifest(
            tmp_path,
            _manifest(
                f"20261210-{100000 + index * 100:06d}-a1b2c3d4",
                moment.isoformat(),
            ),
        )
    summaries = list_snapshots(tmp_path)
    assert [item.snapshot_id for item in summaries] == [
        "20261210-100200-a1b2c3d4",
        "20261210-100100-a1b2c3d4",
        "20261210-100000-a1b2c3d4",
    ]
    assert all(item.file_count == 2 for item in summaries)
    assert all(item.total_bytes == 2058 for item in summaries)


def test_list_snapshots_handles_z_suffix_and_ties(tmp_path: Path) -> None:
    save_manifest(
        tmp_path, _manifest("20261210-100001-cccccccc", "2026-12-10T10:00:01Z")
    )
    save_manifest(
        tmp_path, _manifest("20261210-100001-dddddddd", "2026-12-10T10:00:01+00:00")
    )
    summaries = list_snapshots(tmp_path)
    # Equal timestamps: tie broken by snapshot id, descending.
    assert [item.snapshot_id for item in summaries] == [
        "20261210-100001-dddddddd",
        "20261210-100001-cccccccc",
    ]


def test_list_snapshots_skips_invalid_entries(tmp_path: Path) -> None:
    save_manifest(
        tmp_path, _manifest("20261210-100000-a1b2c3d4", "2026-12-10T10:00:00+00:00")
    )
    bad = tmp_path / "deeptutor/snapshots/20261210-100001-b1b2c3d4/manifest.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{ not json", encoding="utf-8")
    stray = tmp_path / "deeptutor/snapshots/leftover-dir"
    stray.mkdir(parents=True)
    # The legacy experiment path must be ignored entirely.
    legacy = tmp_path / "deeptutor/sync/snapshot.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}", encoding="utf-8")

    summaries = list_snapshots(tmp_path)
    assert [item.snapshot_id for item in summaries] == ["20261210-100000-a1b2c3d4"]


def test_list_snapshots_empty(tmp_path: Path) -> None:
    assert list_snapshots(tmp_path) == []


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "/etc/passwd",
        "../outside.json",
        "a/../../outside.json",
        "a/./b.json",
        "C:/win/path.json",
        "back\\slash.json",
        "a/\x00b",
        "//double-slash",
    ],
)
def test_safe_target_rejects_escapes(tmp_path: Path, bad: str) -> None:
    with pytest.raises(UnsafeTargetError):
        safe_target(tmp_path, bad)


def test_safe_target_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text("x", encoding="utf-8")
    inside = tmp_path / "inside"
    inside.mkdir()
    (inside / "link").symlink_to(outside)

    with pytest.raises(UnsafeTargetError):
        safe_target(inside, "link/secret.json")


def test_safe_target_accepts_normal_paths(tmp_path: Path) -> None:
    target = safe_target(tmp_path, "a/b/c.json")
    assert target == tmp_path / "a" / "b" / "c.json"


def test_new_snapshot_id_format() -> None:
    moment = datetime(2026, 12, 10, 9, 8, 7, tzinfo=timezone.utc)
    assert new_snapshot_id("0123456789abcdef", now=moment) == "20261210-090807-01234567"
    assert new_snapshot_id("short", now=moment) == "20261210-090807-short"


def test_valid_snapshot_id() -> None:
    assert valid_snapshot_id("20261210-114512-a1b2c3d4")
    assert not valid_snapshot_id("../evil")
    assert not valid_snapshot_id("with/slash")
    assert not valid_snapshot_id("")
