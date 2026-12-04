"""test_nightly_backup.py - the nightly backup (Prof. Saha, 17 Nov 2026).

REAL: ops/nightly_backup.sh and ops/backup_split.py, run as cron runs them.
FAKED: `docker` - a stand-in on PATH that answers like the app container
(the roster line the app prints on import, then the export; a small archive
for the server files).
"""
import gzip
import io
import json
import os
import stat
import subprocess
import tarfile

import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
EXPORT = {
    "students": [
        {"id": "s1", "username": "a@psu.edu", "password_hash": "$2b$secret", "created_at": "2026-11-06T20:00:00+00:00"},
        {"id": "s2", "username": "b@psu.edu", "password_hash": "$2b$secret", "created_at": "2026-11-07T05:00:00+00:00"}],
    # 04:59 UTC on the 7th is 11:59 PM Eastern on the 6th - the evening it was made.
    "mt_submissions": [
        {"id": 1, "student_id": "s1", "created_at": "2026-11-07T04:59:00+00:00"},
        {"id": 2, "student_id": "s1", "created_at": "2026-11-07T05:00:00+00:00"}],
    "solved": [{"student_id": "s1", "problem_slug": "put", "solved_at": "2026-11-06T22:00:00+00:00"}],
    "problems": [{"id": "p1", "slug": "put", "created_at": "2026-10-06T00:00:00+00:00"}],
}


def _archive() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = b"{}"
        info = tarfile.TarInfo("data/chunk_pool.json")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def server(tmp_path):
    """A fake `docker` on PATH, and where its answers come from."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (tmp_path / "export.json").write_text(json.dumps(EXPORT))
    (tmp_path / "files.tar.gz").write_bytes(_archive())
    fake = bindir / "docker"
    fake.write_text(f"""#!/usr/bin/env bash
# compose exec -T app <cmd...>
shift 4
if [ -f "{tmp_path}/fail" ]; then echo "container is down" >&2; exit 1; fi
case "$1 $2" in
  "python -")  cat >/dev/null; echo "  sign-in roster: 3 address(es) - a@psu.edu"; cat "{tmp_path}/export.json"; echo ;;
  "python -c") exit 0 ;;
  "tar czf")   echo "tar: Removing leading / from member names" >&2; cat "{tmp_path}/files.tar.gz" ;;
  "rm -f")     exit 0 ;;
  *) echo "unexpected: $*" >&2; exit 2 ;;
esac
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    out = tmp_path / "backups"
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "ACADIA_BACKUP_DIR": str(out)}

    def run(day="2026-11-06"):
        return subprocess.run([os.path.join(ROOT, "ops", "nightly_backup.sh"), day],
                              env=env, capture_output=True, text=True, timeout=60)
    return type("Server", (), {"run": staticmethod(run), "out": out, "dir": tmp_path})


def test_a_night_is_backed_up_whole(server):
    r = server.run()
    assert r.returncode == 0, r.stderr + r.stdout
    assert "backup of 2026-11-06 done" in r.stdout
    day = server.out / "2026-11-06"
    subs = json.loads((day / "mt_submissions.json").read_text())
    assert [s["id"] for s in subs] == [1], "11:59 PM Eastern belongs to that evening"
    assert [s["id"] for s in json.loads((day / "students.json").read_text())] == ["s1"]
    assert json.loads((day / "solved.json").read_text()) and json.loads((day / "problems.json").read_text()) == []
    full = json.loads((day / "full" / "database" / "mt_submissions.json").read_text())
    assert [s["id"] for s in full] == [1, 2], "the full copy holds every row"
    with tarfile.open(day / "full" / "server_files.tar.gz") as tf:
        assert "data/chunk_pool.json" in tf.getnames()
    assert "mt_submissions" in (day / "summary.txt").read_text()
    assert not list(server.out.glob(".partial-*"))


def test_no_password_hash_is_ever_written(server):
    assert server.run().returncode == 0
    for path in (server.out / "2026-11-06").rglob("*.json"):
        assert "password_hash" not in path.read_text() and "$2b$" not in path.read_text(), path


def test_only_the_backup_account_can_read_it(server):
    assert server.run().returncode == 0
    mode = (server.out / "2026-11-06" / "students.json").stat().st_mode
    assert not mode & (stat.S_IRGRP | stat.S_IROTH), oct(mode)


def test_a_failed_night_keeps_the_good_backup_and_says_so(server):
    assert server.run().returncode == 0
    (server.dir / "fail").write_text("1")
    r = server.run()
    assert r.returncode != 0
    assert "backup of 2026-11-06 FAILED" in r.stdout
    good = json.loads((server.out / "2026-11-06" / "mt_submissions.json").read_text())
    assert [s["id"] for s in good] == [1], "a failed run must not replace a good backup"
