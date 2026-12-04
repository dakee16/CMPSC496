#!/usr/bin/env bash
# nightly_backup.sh - back up all of ACADIA's data, once a night (asked for by
# Prof. Saha, 17 Nov 2026). Runs on the server HOST from cron, outside the app:
#
#   0 5 * * * /home/ubuntu/acadia/ops/nightly_backup.sh >> /home/ubuntu/acadia-backups/backup.log 2>&1
#
# 05:00 UTC is midnight Eastern (1 AM in summer time), so the day backed up is
# the Eastern day that just ended. Give a date to back up a particular day:
#   ops/nightly_backup.sh 2026-11-17
#
# Writes ~/acadia-backups/<day>/ (ACADIA_BACKUP_DIR to change it):
#   <table>.json, summary.txt    that day's records (ops/backup_split.py)
#   full/database/*.json         every table in full, that night
#   full/server_files.tar.gz     the server's /data: saved tests, roadmaps, the
#                                grading database (+ a clean copy of it), logs
#
# Read-only for the site: it reads the database and the files, and writes only
# into the backup folder. A run that fails leaves .partial-<day> and a FAILED
# line in the log, and never replaces a good backup of that day.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${ACADIA_BACKUP_DIR:-$HOME/acadia-backups}"
DAY="${1:-$(python3 -c 'from datetime import datetime, timedelta; from zoneinfo import ZoneInfo
print((datetime.now(ZoneInfo("America/New_York")) - timedelta(hours=12)).date())')}"
trap 'echo "$(date -u "+%F %T") UTC  backup of $DAY FAILED (line $LINENO)"' ERR

umask 077                          # student data: only this account may read it
mkdir -p "$OUT"
TMP="$OUT/.partial-$DAY"
rm -rf "$TMP"
mkdir -p "$TMP/full"

# 1. The database, every table (the app prints its roster first - keep the JSON).
docker compose exec -T app python - < ops/backup_dump.py | grep '^{' > "$TMP/full/all_tables.json"
python3 ops/backup_split.py "$TMP/full/all_tables.json" "$DAY" "$TMP"
rm -f "$TMP/full/all_tables.json"

# 2. The server's files. The grading database is in use, so a clean copy of it
#    is taken first with SQLite's own backup, and archived alongside.
docker compose exec -T app python -c "import sqlite3
s = sqlite3.connect('file:/data/grading_sessions.sqlite3?mode=ro', uri=True)
d = sqlite3.connect('/tmp/grading_sessions_copy.sqlite3'); s.backup(d); d.close(); s.close()"
docker compose exec -T app tar czf - -C / data tmp/grading_sessions_copy.sqlite3 \
    > "$TMP/full/server_files.tar.gz" 2> >(grep -v "Removing leading" >&2)
docker compose exec -T app rm -f /tmp/grading_sessions_copy.sqlite3

# 3. Only now replace that day's backup.
rm -rf "${OUT:?}/$DAY"
mv "$TMP" "$OUT/$DAY"
echo "$(date -u '+%F %T') UTC  backup of $DAY done ($(du -sh "$OUT/$DAY" | cut -f1))"
