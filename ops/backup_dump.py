"""backup_dump.py - every ACADIA database table, in full, as one JSON object.

Run INSIDE the app container (it reads the app's own database settings):

    docker compose exec -T app python - < ops/backup_dump.py

Prints {"table": [rows...], ...} on one line. Importing the app prints its
sign-in roster first, so callers keep only the line starting with "{"
(ops/nightly_backup.sh does). Read-only. password_hash is left out: a backup
on disk should not carry everyone's password hashes; after a restore,
students reset their password.

Paged in a stable order - PostgREST returns at most 1000 rows per request,
and pages without an order can skip or repeat rows. Each table's row count is
checked against the database and reported on stderr.
"""
import json
import sys

from frontend import api_server

TABLES = ["assignments", "problems", "students", "mt_sessions", "mt_submissions",
          "mt_messages", "mt_designs", "mt_graphs", "solved", "student_interactions",
          "interactions", "steps"]


def _order(cols: list) -> list:
    if "id" in cols:
        return ["id"]
    if "session_id" in cols:
        return ["session_id"]
    if {"student_id", "problem_slug"} <= set(cols):
        return ["student_id", "problem_slug"]
    return cols[:1]


def dump(sb) -> dict:
    out = {}
    for t in TABLES:
        first = sb.table(t).select("*").limit(1).execute().data
        cols = list(first[0]) if first else []
        rows, off = [], 0
        while cols:
            q = sb.table(t).select("*")
            for c in _order(cols):
                q = q.order(c)
            page = q.range(off, off + 999).execute().data or []
            rows += page
            if len(page) < 1000:
                break
            off += 1000
        for r in rows:
            r.pop("password_hash", None)
        count = sb.table(t).select("*", count="exact").limit(1).execute().count
        if count != len(rows):
            print(f"WARNING {t}: exported {len(rows)} rows, database has {count}", file=sys.stderr)
        print(f"{t}: {len(rows)} rows", file=sys.stderr)
        out[t] = rows
    return out


if __name__ == "__main__":
    print(json.dumps(dump(api_server.get_supabase()), default=str))
