# Syncing Learning Data Between Machines

[Handbook](README.md) · [Storage](DATA_STORAGE.md)

`deeptutor sync` moves the **core learning state** between machines through a
git repository you own, so you can start an unfinished Mastery Path on another
machine and continue where you left off. It is manual by design — nothing
syncs in the background, and no data leaves the machine until you run a
command.

## What syncs (and what never does)

Sync copies an explicit allowlist of small state files (~1-2 MB) defined in
[`deeptutor/services/sync/allowlist.py`](../deeptutor/services/sync/allowlist.py):

| Store | Path (below the runtime home) | Contents |
| --- | --- | --- |
| learning_journal | `data/learning_journal/journal.json` | Soft learning journal entries |
| learning | `data/user/workspace/learning/mastery/mastery.sqlite3` | Mastery Path progress (safe online-backup copy) |
| reading | `data/user/workspace/reading/` | Catalog, per-material manifests/outlines, annotations, positions, bookmarks |
| memory | `data/memory/` | L1 trace JSONL and L2/L3 markdown |
| notebook | `data/user/workspace/notebook/` | Favorite collections and index |
| personas | `data/user/workspace/personas/` | Persona definitions |
| book | `data/user/workspace/book/` | Book engine progress (currently sparse) |
| suggestions | `data/user/workspace/suggestions/` | Starter suggestions |

Everything else stays on the machine by construction — the list is an
allowlist, not a blacklist. In particular, credentials
(`data/user/settings/auth.json`, `model_catalog.json`, `integrations.json`),
`data/system/`, chat history, knowledge bases, parse caches, logs, lock
files, and sqlite `-wal`/`-shm` sidecars are never uploaded. Tests pin this
in `tests/services/sync/test_allowlist.py`.

Reading materials sync their *progress* (annotations, positions, bookmarks)
but not the uploaded documents or derived pages (`raw/`, `media/`, `render/`,
`assets/`, `units/`, `revisions/`): re-import the source on the other machine
if you need the reader view there. Set
`deeptutor.services.sync.allowlist.INCLUDE_READING_UNITS = True` to also sync
extracted unit text.

## Remote layout

Each machine appends full-state snapshots to one dedicated **orphan branch**
(default `deeptutor-sync`) of the repository you choose:

```
deeptutor/snapshots/<YYYYMMDD-HHMMSS>-<machine8>/manifest.json
deeptutor/snapshots/<YYYYMMDD-HHMMSS>-<machine8>/<mirror of the data tree>
```

The branch shares no history with `main`, and sync's staging clone fetches
and pushes **only** that branch — other automation using the repository
(such as OpenClaw memories on `main`) is never touched. "The latest
snapshot" is the manifest with the newest `created_at`; there is no pointer
file to conflict over when two machines push concurrently (a push race is
resolved by fetch + rebase, then retried under a fresh snapshot id).

Each machine prunes only **its own** old snapshots (`--prune-keep 20` on
push). A legacy `deeptutor/sync/snapshot.json` in some repositories is an
abandoned experiment and is ignored.

## Setting up

```bash
# once per machine; credentials come from the machine's own git setup
deeptutor sync init --repo https://github.com/<you>/<memories>.git --branch deeptutor-sync
```

`init` validates that the remote is reachable with the machine's git
credentials before writing anything locally. If the repository is (or
becomes) private, make sure HTTPS credential helpers or SSH deploy keys work
on each machine before running `init`; otherwise commands fail with an
`auth` error.

## Cross-machine workflow

On the machine you are leaving:

```bash
deeptutor sync push          # snapshot the allowlisted state and push
```

On the machine you are picking up:

```bash
deeptutor sync pull --list   # see what snapshots exist
deeptutor sync pull          # restore the latest (or --snapshot <id>)
deeptutor start              # continue learning where you left off
```

Useful variants:

- `deeptutor sync pull --dry-run` — show what would be restored, write nothing.
- `deeptutor sync pull --snapshot <id>` — restore a specific snapshot.
- `deeptutor sync status [--offline]` — configuration, remote head, and whether
  local files drifted from the last synced baseline.

### Safety gates on pull

- **A running backend is refused.** Sync detects the launcher pid and probes
  `/health/live` on the configured backend port; a live backend holds learning
  state in memory and would overwrite the restored files. Confirm explicitly
  or pass `--force` (ideally after `deeptutor stop`).
- **Unsynced local work is protected.** Restoring *another machine's*
  snapshot while local files differ from the last synced baseline (the last
  pull, or the last push for machines that never pulled) aborts with the
  changed file list. Push first, or pass `--force`.
- **Every pull backs up first.** The current allowlisted state is copied to
  `data/.sync/backups/pre-pull-<timestamp>` (five kept) before anything is
  written.
- **Snapshots are verified.** Every file's sha256 in the manifest is checked
  against the fetched bytes before restore; manifest paths are untrusted
  input and cannot escape the data tree.
- **Sqlite is restored whole.** `-wal`/`-shm`/`-journal` sidecars are removed
  before the main file is replaced, so a stale write-ahead log can never
  replay over fresh bytes. Snapshots themselves are taken through
  `sqlite3`'s online-backup API and include un-checkpointed WAL rows.
- **Files the snapshot does not mention are kept** and reported as
  "local-only"; repeated pulls are idempotent.

Snapshots are full states, not merges: pulling always means "adopt this
machine's latest state". When two machines both have new work, push each
machine's state in turn and pull it where you need it; overwritten local
data survives in the pre-pull backup and in that machine's pushed snapshots.

## Local footprint

All sync machinery lives under `data/.sync/` (never synced itself):

| Path | Purpose |
| --- | --- |
| `repo/` | Staging git clone of the `deeptutor-sync` branch only |
| `machine_id` | One-time uuid identifying this machine (0o600) |
| `sync.lock` | Cross-process lock serializing push/pull on this machine |
| `backups/` | Pre-pull backups (five kept) |

Configuration lives in `data/user/settings/sync.json` (version 1) with the
remote URL, branch, and bookkeeping for the last push/pull. `deeptutor sync
status` summarizes all of it.

## Implementation notes

- Code: `deeptutor/services/sync/` — `config`, `allowlist`, `sqlite_io`,
  `git_backend`, `staging`, `snapshot`, `service`. Tests:
  `tests/services/sync/`, `tests/cli/test_sync_cli.py`.
- Git is invoked as argv lists (never a shell) with a 180 s timeout and
  terminal prompts disabled; failures are classified as `missing`, `auth`,
  `network`, `not_found`, `non_fast_forward`, `timeout`, or `other` so the
  CLI can suggest the actual fix.
- The staging clone pins `core.autocrlf=false` and a `* -text`
  `.gitattributes`, so blobs are byte-identical on every platform and hash
  verification survives Windows checkouts.
- The CLI accepts `--home` on every subcommand and never imports server or
  web modules, so it works in CLI-only installs.
