"""backup_split.py - turn one full export into a night's backup folder.

    python3 ops/backup_split.py <export.json> <YYYY-MM-DD> <folder>

Writes, for that US Eastern day:
    <folder>/<table>.json         the rows CREATED that day, one file per table
    <folder>/summary.txt          how many rows of each
    <folder>/full/database/*.json every table in full, as it stood that night

Days are Eastern time: the class is at Penn State, and a submission at 9 PM
Eastern belongs to that evening, not to "tomorrow" in UTC. Runs on the server
host, outside the app container - standard library only.
"""
import json
import os
import sys
from datetime import date, datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# The column that says when each row was made.
DATE_COL = {"assignments": "created_at", "problems": "created_at", "students": "created_at",
            "mt_sessions": "started_at", "mt_submissions": "created_at",
            "mt_messages": "created_at", "mt_designs": "created_at", "mt_graphs": "created_at",
            "solved": "solved_at", "student_interactions": "created_at"}


def et_day(ts):
    if not ts:
        return None
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(ET).date()


def split(data: dict, day: date, folder: str) -> dict:
    """{table: rows written for `day`}. Also writes the full copy."""
    os.makedirs(os.path.join(folder, "full", "database"), exist_ok=True)
    counts, lines = {}, [f"ACADIA - data created on {day.strftime('%A %d %B %Y')} "
                         "(US Eastern time)", ""]
    for t, rows in data.items():
        for r in rows:
            r.pop("password_hash", None)
        with open(os.path.join(folder, "full", "database", f"{t}.json"), "w") as f:
            json.dump(rows, f, indent=1, default=str)
    for t, col in DATE_COL.items():
        rows = [r for r in data.get(t, []) if et_day(r.get(col)) == day]
        with open(os.path.join(folder, f"{t}.json"), "w") as f:
            json.dump(rows, f, indent=1, default=str)
        counts[t] = len(rows)
        lines.append(f"  {t:22} {len(rows):5} rows")
    lines += ["", "full/ holds every table in full and the server's files, as they stood that night."]
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return counts


if __name__ == "__main__":
    export, day, folder = sys.argv[1], date.fromisoformat(sys.argv[2]), sys.argv[3]
    with open(export) as f:
        counts = split(json.load(f), day, folder)
    print(f"{day}: " + ", ".join(f"{t} {n}" for t, n in counts.items() if n))
