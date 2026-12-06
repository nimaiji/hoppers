"""``hoppers snapshot`` and ``hoppers restore``: save and load service state as one file.

Against a running service (it needs ``--admin-token``):

    hoppers snapshot --url http://localhost:8000 --token T -o backup.hsnap
    hoppers restore backup.hsnap --url http://localhost:8000 --token T

Directly on the data files (stop the service first for restore):

    hoppers snapshot --session-db sessions.db --memory-db memory.db --kv kv.json -o backup.hsnap
    hoppers restore backup.hsnap --session-db sessions.db --memory-db memory.db --kv kv.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.error
import urllib.request

from hoppers.snapshot import Snapshot, SnapshotError, restore, snapshot


def _add_target_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", help="base URL of a running `hoppers serve`")
    p.add_argument("--token", default=os.environ.get("HOPPERS_ADMIN_TOKEN"),
                   help="admin token (default: $HOPPERS_ADMIN_TOKEN)")
    p.add_argument("--wait", type=float, default=30.0, help="seconds to let running turns finish")
    p.add_argument("--session-db", metavar="PATH", help="SQLite sessions file")
    p.add_argument("--memory-db", metavar="PATH", help="SQLite long-term memory file")
    p.add_argument("--kv", metavar="PATH", help="KeyValueStore JSON file")


def _call(method: str, url: str, token: str | None, data: bytes | None = None) -> tuple[bytes, dict]:
    if not token:
        raise SystemExit("an admin token is needed: --token or $HOPPERS_ADMIN_TOKEN")
    req = urllib.request.Request(url, data=data, method=method, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", "")
        except Exception:
            msg = ""
        raise SystemExit(f"HTTP {e.code} from {url}: {msg}") from None
    except urllib.error.URLError as e:
        raise SystemExit(f"cannot reach {url}: {e.reason}") from None


def _local_targets(a: argparse.Namespace):
    if not (a.session_db or a.memory_db or a.kv):
        raise SystemExit("give --url, or at least one of --session-db, --memory-db, --kv")
    sessions = memory = None
    extras = {}
    if a.session_db:
        from hoppers.sessions import SQLiteSessionStore

        sessions = SQLiteSessionStore(a.session_db)
    if a.memory_db:
        from hoppers.memory import SQLiteMemoryStore

        memory = SQLiteMemoryStore(a.memory_db, max_per_session=None)
    if a.kv:
        from hoppers.toolchain.kv import KeyValueStore

        extras["kv"] = KeyValueStore(a.kv)
    return sessions, memory, extras or None


def snapshot_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hoppers snapshot", description="Save service state to one file.")
    p.add_argument("-o", "--output", required=True, help="file to write (.hsnap; .json is uncompressed)")
    _add_target_args(p)
    a = p.parse_args(argv)
    if a.url:
        body, _ = _call("GET", f"{a.url.rstrip('/')}/v1/snapshot?wait={a.wait:g}", a.token)
        try:
            snap = Snapshot.loads(body)
        except SnapshotError as e:
            raise SystemExit(f"server sent a bad snapshot: {e}") from None
    else:
        sessions, memory, extras = _local_targets(a)
        snap = asyncio.run(snapshot(None, sessions=sessions, memory=memory, extras=extras))
    path = snap.save(a.output)
    print(f"wrote {path} ({os.path.getsize(path)} bytes): {snap.counts()}")
    return 0


def restore_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hoppers restore", description="Load a snapshot file.")
    p.add_argument("file")
    p.add_argument("--merge", action="store_true", help="add to existing data instead of replacing it")
    p.add_argument("--partial", action="store_true", help="skip sections that have no target")
    _add_target_args(p)
    a = p.parse_args(argv)
    try:
        snap = Snapshot.load(a.file)
    except (OSError, SnapshotError) as e:
        raise SystemExit(f"cannot read {a.file}: {e}") from None
    if a.url:
        q = f"mode={'merge' if a.merge else 'replace'}&wait={a.wait:g}" + ("&partial=1" if a.partial else "")
        body, _ = _call("PUT", f"{a.url.rstrip('/')}/v1/snapshot?{q}", a.token, snap.dumps())
        print(json.loads(body)["restored"])
    else:
        sessions, memory, extras = _local_targets(a)
        try:
            done = asyncio.run(restore(snap, None, sessions=sessions, memory=memory, extras=extras,
                                       replace=not a.merge, partial=a.partial))
        except SnapshotError as e:
            raise SystemExit(str(e)) from None
        print(done)
    return 0


if __name__ == "__main__":
    sys.exit(snapshot_main())
