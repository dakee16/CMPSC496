"""
grades.py - the instructor's grade sheet, and one student's transcript.

WHAT A GRADE IS HERE

PROBLEMS FINISHED over problems in the assignment (Sanan, 4 Dec): ten problems,
seven finished, 7 / 10. The total is the same for every student. See
finished_pairs - "finished" means exactly what it means on the student's own
page, so the student and the instructor always see the same number.

A problem is still worked one STEP at a time, and the record keeps each step's
state as detail (tally): SOLVED - their code passed; SHOWN - the reference was
revealed (never, while MAX_ATTEMPTS is None); NOT DONE. Steps are not the grade:
students are served different splits of the same problem, and one answer can
pass several steps at once.

WHERE THE NUMBERS COME FROM

Nothing here is computed at grading time and stored. Everything is derived, on
read, from the append-only archive in main/archive.py - mt_sessions for what a
student was served, mt_submissions for what they sent. So a grade can never
drift out of step with the record behind it, and the transcript this module
prints IS the evidence for the number beside it.

STEP COUNTS FOR AN UNTOUCHED PROBLEM (step detail only, never the grade)

A student who never opened a problem has no session, so their own records cannot
say how many steps it had. The count comes instead from the class (any student's
session for that slug) and, failing that, from the decomposition pool - what
they WOULD have been served. A problem nobody has opened and that has never been
decomposed contributes zero steps rather than a guess.

READS ONLY. This module writes nothing, and every route that calls it is
instructor-gated: it returns other people's work by design.
"""
from datetime import datetime, timezone

from .sessions import MAX_ATTEMPTS

# A transcript is read by a person, so code blocks in it are wrapped in rules
# rather than left to run into the prose around them.
_RULE = "-" * 72
_HEAVY = "=" * 72


# ── the tally ────────────────────────────────────────────────────────────

def tally(total_steps: int, submissions: list[dict], finished: bool = False) -> dict:
    """One student's step-by-step standing on one problem. Detail for the
    record - the GRADE is problems finished (see finished_pairs).

    `finished`: the student reached the end of the problem, so every step was
    passed - including steps their code answered AHEAD of time. One answer can
    cover several steps (sessions.commit_outcome, covers_chunks) and is saved
    as ONE row, against the first of them; read off the rows alone, a student
    who wrote the whole function at step 1 had "1 of 2 steps" on a problem the
    site had told them was finished (278 of 459 finished HW4 problems).

    `submissions` are that student's mt_submissions rows for this slug, in any
    order. Pure - no client, no I/O - so the rule that decides a grade can be
    exercised without a database.

    A step is SHOWN when it accumulated MAX_ATTEMPTS wrong answers and never a
    right one, because that is exactly the condition under which /grade_chunk
    reveals the reference. Reading it back off the submissions rather than
    storing a flag keeps this in step with the policy: change the attempt limit
    and both change together.

    MAX_ATTEMPTS is None by default - the answer is NEVER revealed, a student
    retries until they get it - so `shown` is then always 0 and every unsolved
    step is simply not done yet. That case has to be spelt out rather than
    inherited: `count(...) >= None` is a TypeError, which took the whole grade
    down the moment any student got anything wrong."""
    by_step: dict[int, list[str]] = {}
    for s in submissions:
        idx = s.get("chunk_index")
        if idx is None:
            continue
        by_step.setdefault(int(idx), []).append(s.get("verdict") or "")

    solved = shown = 0
    for verdicts in by_step.values():
        if "correct" in verdicts:
            solved += 1
        elif MAX_ATTEMPTS is not None and verdicts.count("incorrect") >= MAX_ATTEMPTS:
            shown += 1

    # A total below what we have seen means the count is stale or missing; the
    # evidence outranks it. A denominator must never be smaller than its parts.
    total = max(int(total_steps or 0), len(by_step))
    if finished:
        solved = total - shown
    return {"total": total, "solved": solved, "shown": shown,
            "missed": max(0, total - solved - shown),
            "attempted": bool(by_step)}


def percent(solved: int, total: int) -> int | None:
    """Rounded percentage, or None when there is nothing to grade. None rather
    than 0: a student with no gradeable steps has not scored zero, and a 0%
    would be an accusation the data does not support."""
    return round(100 * solved / total) if total else None


# ── reading the archive ──────────────────────────────────────────────────

_PAGE = 1000           # the most rows the database returns for one request


def _rows(client, table: str, column: str, values: list, select: str,
          order: str) -> list[dict]:
    """Every row of one `in` query, or nothing when there is nothing to ask about.

    Supabase turns an empty `in_` list into a filter that matches everything,
    which on mt_submissions is the whole class's work. Guarding here means no
    caller can trip that.

    EVERY row, page by page. The database hands back at most 1000 rows a
    request and says nothing about the rest. This was one request, so on 4 Dec
    the grade sheet read 1000 of HW4's 1751 submissions: 41 students had
    finished the homework and the sheet showed one of them at 100%. Pages are
    taken in a fixed order (`order`, a unique column) - pages of an
    unordered query can skip or repeat rows."""
    if client is None or not values:
        return []
    out = []
    while True:
        page = (client.table(table).select(select).in_(column, values)
                .order(order).range(len(out), len(out) + _PAGE - 1)
                .execute().data or [])
        out.extend(page)
        if len(page) < _PAGE:
            return out


def step_counts(client, problems: list[dict]) -> dict[str, int]:
    """slug -> how many steps that problem splits into.

    Class sessions first (that is what students were actually served), pool
    second (what the next one would be). Both are read-only; this never
    triggers a decomposition, which would turn opening a grade sheet into
    minutes of model work."""
    slugs = [p["slug"] for p in problems]
    counts: dict[str, int] = {}
    for row in _rows(client, "mt_sessions", "slug", slugs, "slug, total_chunks",
                     "session_id"):
        n = int(row.get("total_chunks") or 0)
        if n > counts.get(row["slug"], 0):
            counts[row["slug"]] = n

    from .run_phase1 import pooled_step_count
    for p in problems:
        if not counts.get(p["slug"]):
            try:
                counts[p["slug"]] = pooled_step_count(p)
            except Exception:
                counts[p["slug"]] = 0        # an unreadable pool is not a grade
    return counts


def assignment_problems(client, assignment_id: str) -> list[dict]:
    """Every READY problem in one assignment, with the fields the pool key
    needs. Unready problems are excluded because students were never served
    them, so grading anyone against them would mark work nobody could do.

    `context` is one of those fields. content_hash() folds context_prefix and
    context_suffix into the key, so a METHOD problem read back without them
    hashes as though it were a plain function and matches nothing in the chunk
    pool - every class problem then counted 0 steps, the denominator came out
    0, and a sheet with real submissions behind it rendered as "nothing to
    grade". See main/sessions.context_of."""
    from .sessions import context_of
    rows = client.table("problems").select(
        "slug, title, description, solution, ready, context, group_slug, "
        "group_title, group_description").eq(
        "assignment_id", assignment_id).eq("ready", True).order(
        # The teacher's order, not the alphabet - see _group_columns in
        # frontend/api_server.py for why these two columns carry it.
        "group_order").order("member_order").order(
        "slug").execute().data or []
    return [{**r, **context_of(r)} for r in rows]


def roster(client) -> list[dict]:
    """The class, surname first. Students only - an instructor's own practice
    runs are not coursework and would pad the sheet with staff."""
    from .auth import full_name

    rows = client.table("students").select(
        "id, username, first_name, last_name").eq(
        "role", "student").execute().data or []
    for r in rows:
        r["name"] = full_name(r)
    return sorted(rows, key=lambda r: ((r.get("last_name") or "").lower(),
                                       (r.get("first_name") or "").lower(),
                                       r["username"]))


def finished_pairs(sessions: list[dict], solved: list[dict]) -> set[tuple[str, str]]:
    """(student_id, slug) for every problem a student has FINISHED.

    THE GRADE IS PROBLEMS FINISHED over problems in the assignment (Sanan, 4
    Dec): four problems, four finished, 4 / 4. The total is the same for every
    student, whatever steps their problems were split into. Finished means the
    same here as on the student's own page (main/student_progress.py, status
    solved or helped), so the two can never disagree: a session that reached
    its end, or a `solved` row. Answers are never revealed (MAX_ATTEMPTS is
    None), so the only way to the end is the student's own passing code."""
    done = {(r["student_id"], r["slug"]) for r in sessions if r.get("completed_at")}
    return done | {(r["student_id"], r["problem_slug"]) for r in solved}


def own_steps(visits: list[dict]) -> int:
    """How many steps THIS student was served on one problem, from their own
    sessions for it (oldest first): one they finished, else any they opened,
    else 0 - and the caller falls back to the class-wide step_counts().

    Never the class-wide maximum first: a student served a two-step split of a
    problem someone else got in three would be graded "2 of 3", a step they
    were never given. One rule, shared by the transcript, the report and the
    grades file, so the three can never disagree."""
    return next((int(v["total_chunks"]) for v in visits
                 if v.get("completed_at") and v.get("total_chunks")), 0) \
        or next((int(v["total_chunks"]) for v in visits if v.get("total_chunks")), 0)


def grades_file(client, assignment_id: str) -> tuple[str, str]:
    """(filename, text): every student's grade on one assignment, and each
    question's step credit under it. Numbers only.

        Ana Lee (abc123@psu.edu) - 3/4
          Q1. CacheList.put - 2/2
          Q2. CacheList.get - 1/3

    The class report carries every message, plan and submission and reads each
    student's whole history - minutes for a class, when all the instructor
    wanted was the numbers. This is a handful of class-wide reads, and the
    numbers are the SAME rules: the grade is finished_pairs (problems completed
    over problems), each question is tally() with the student's own step
    count - exactly what the grade sheet, the transcript and the report say."""
    meta = (client.table("assignments").select("id, name").eq(
        "id", assignment_id).limit(1).execute().data or [{}])[0]
    problems = assignment_problems(client, assignment_id)
    slugs = [p["slug"] for p in problems]
    counts = step_counts(client, problems)
    sessions = _rows(client, "mt_sessions", "slug", slugs,
                     "student_id, slug, total_chunks, started_at, completed_at",
                     "session_id")
    done = finished_pairs(sessions, _rows(
        client, "solved", "problem_slug", slugs, "student_id, problem_slug", "id"))
    visits: dict[tuple, list] = {}
    for r in sorted(sessions, key=lambda r: str(r.get("started_at") or "")):
        visits.setdefault((r["student_id"], r["slug"]), []).append(r)
    subs: dict[tuple, list] = {}
    for r in _rows(client, "mt_submissions", "slug", slugs,
                   "student_id, slug, chunk_index, verdict", "id"):
        subs.setdefault((r["student_id"], r["slug"]), []).append(r)

    name = meta.get("name") or assignment_id
    out = [f"{name} - grades",
           f"Generated: {_when(datetime.now(timezone.utc).isoformat())}",
           f"Grade = problems completed / {len(problems)} problems. "
           "Each question = steps passed / steps.", ""]
    if not problems:
        out.append("No problem in this assignment is ready yet, so there is nothing to grade.")
    for st in roster(client) if problems else []:
        sid = st["id"]
        completed = sum((sid, s) in done for s in slugs)
        out.append(f"{st['name']} ({st['username']}) - {completed}/{len(slugs)}")
        for i, p in enumerate(problems, 1):
            key = (sid, p["slug"])
            t = tally(own_steps(visits.get(key, [])) or counts.get(p["slug"], 0),
                      subs.get(key, []), key in done)
            out.append(f"  Q{i}. {p.get('title') or p['slug']} - {t['solved']}/{t['total']}")
        out.append("")

    stem = "-".join(filter(None, "".join(
        c if c.isalnum() else " " for c in name.lower()).split()))
    return f"{stem or 'assignment'}-grades.txt", "\n".join(out).rstrip() + "\n"


def grade_sheet(client, assignment_id: str) -> dict:
    """One row per student for one assignment.

    Three reads for the whole class, not three per student: a section of
    seventy against an assignment of ten problems would otherwise be hundreds
    of round trips to render one table."""
    problems = assignment_problems(client, assignment_id)
    slugs = [p["slug"] for p in problems]
    sessions = _rows(client, "mt_sessions", "slug", slugs,
                     "student_id, slug, completed_at", "session_id")
    sent = {(r["student_id"], r["slug"]) for r in
            _rows(client, "mt_submissions", "slug", slugs, "student_id, slug", "id")}
    done = finished_pairs(sessions, _rows(
        client, "solved", "problem_slug", slugs, "student_id, problem_slug", "id"))
    opened = {(r["student_id"], r["slug"]) for r in sessions} | sent

    # THREE STATES, NOT TWO. "Missing" beside a name that spent an hour on the
    # problem is wrong - but so was the old fix, counting a student who only
    # OPENED a problem as "Submitted": an instructor saw "Submitted, 0 solved"
    # and could not tell what had happened. Sent code, opened only, and
    # nothing at all are three different things, and the sheet says which.
    senders = {sid for sid, _ in sent | done}
    starters = {sid for sid, _ in opened}

    rows = []
    for st in roster(client):
        sid = st["id"]
        completed = sum((sid, s) in done for s in slugs)
        in_progress = sum((sid, s) in opened and (sid, s) not in done for s in slugs)
        rows.append({"student_id": sid, "name": st["name"],
                     "username": st["username"],
                     "submitted": sid in senders,
                     "status": ("submitted" if sid in senders else
                                "started" if sid in starters else "missing"),
                     "completed": completed, "in_progress": in_progress,
                     "not_started": len(slugs) - completed - in_progress,
                     "total": len(slugs), "percent": percent(completed, len(slugs))})
    return {"assignment_id": assignment_id, "problems": len(problems),
            "students": rows}


# ── the transcript ───────────────────────────────────────────────────────

def _when(iso: str | None) -> str:
    """A timestamp a person can read, or a dash. Never raises on a value the
    database happened to store in another shape - a transcript that fails over
    one odd row is worth less than one with a dash in it."""
    if not iso:
        return "-"
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime(
            "%Y-%m-%d %H:%M UTC")
    except ValueError:
        return str(iso)


def _block(text: str, indent: str = "    ") -> str:
    """Indent a code or chat blob so it cannot be mistaken for transcript
    structure, and never emit nothing where a block was announced."""
    body = (text or "").rstrip()
    if not body:
        return indent + "(empty)"
    return "\n".join(indent + line for line in body.splitlines())


def render_graph(graph: dict | None) -> str:
    """A graph as text, because the transcript is a text file.

    Nodes with their kind, then edges as arrows. The kind is what the plan and
    the code graph have in common (see main/graphs.py), so it is what makes the
    two comparable when they are read one after the other."""
    if not graph or not graph.get("nodes"):
        return "    (none recorded)"
    lines = [f"    {n.get('id', '?'):<6} [{n.get('kind', 'step'):^6}] "
             f"{n.get('label', '')}" for n in graph["nodes"]]
    edges = graph.get("edges") or []
    if edges:
        lines.append("    flow:")
        for e in edges:
            label = f"  ({e['label']})" if e.get("label") else ""
            lines.append(f"      {e.get('src')} -> {e.get('dst')}{label}")
    return "\n".join(lines)


def _design_link(client, path: str | None) -> str:
    """A time-limited link to a design image, or a note saying why there is
    none. The bucket is private and must stay that way - these are student work
    products - so the transcript carries a signed URL, not a path only the
    database can resolve."""
    if not path:
        return "image not stored"
    try:
        from .archive import DESIGN_BUCKET
        signed = client.storage.from_(DESIGN_BUCKET).create_signed_url(
            path, 7 * 24 * 3600)
        return signed.get("signedURL") or signed.get("signedUrl") or path
    except Exception as e:
        # Say what went wrong rather than printing a path that looks like a
        # link and is not one.
        return f"{path}  (no link: {str(e)[:80]})"


def transcript(client, assignment_id: str, student_id: str) -> tuple[str, str]:
    """(filename, text) - everything recorded for one student on one
    assignment, in the order a grader reads it.

    Per problem: what they scored, then the planning conversation, then the
    diagram they uploaded, then both graphs, then every submission with its
    verdict. That order is deliberate - it is the order the student worked in,
    so a grader can see WHERE a wrong answer came from and not only that it was
    wrong."""
    from .archive import student_history
    from .auth import full_name

    student = (client.table("students").select(
        "id, username, first_name, last_name").eq(
        "id", student_id).limit(1).execute().data or [None])[0]
    if student is None:
        raise LookupError(f"no student {student_id}")
    name = full_name(student)

    meta = (client.table("assignments").select("id, name").eq(
        "id", assignment_id).limit(1).execute().data or [{}])[0]
    problems = assignment_problems(client, assignment_id)
    counts = step_counts(client, problems)
    history = student_history(client, student_id)
    done = finished_pairs(history.get("sessions") or [], client.table("solved").select(
        "student_id, problem_slug").eq("student_id", student_id).execute().data or [])

    def for_slug(key, slug):
        return [r for r in (history.get(key) or []) if r.get("slug") == slug]

    completed = 0
    bodies = []
    for i, p in enumerate(problems, 1):
        slug = p["slug"]
        subs = for_slug("submissions", slug)
        # THIS STUDENT'S OWN STEP COUNT, for the same reason the student-facing
        # sheet uses it (main/student_progress.py): step_counts() reports the
        # largest total_chunks any session for this slug ever had, so a student
        # served a two-chunk decomposition of a problem someone else got in
        # three was reported to their instructor as "3 total | 2 solved | 1 not
        # done" - a step they were never given, recorded against them. Prefer a
        # session they FINISHED, then any they opened, then the class-wide
        # count for a problem they have no session for.
        finished = (student_id, slug) in done
        completed += finished
        t = tally(own_steps(for_slug("sessions", slug)) or counts.get(slug, 0),
                  subs, finished)

        out = [_HEAVY, f"PROBLEM {i} of {len(problems)}: {p.get('title') or slug}",
               f"slug: {slug}", _HEAVY, "",
               f"Completed: {'yes' if finished else 'no'}",
               f"Steps: {t['total']} total | {t['solved']} solved | "
               f"{t['shown']} answer shown | {t['missed']} not done", ""]

        sessions = for_slug("sessions", slug)
        if sessions:
            out.append("SESSIONS")
            for s in sessions:
                out.append(f"  started {_when(s.get('started_at'))}  "
                           f"finished {_when(s.get('completed_at'))}  "
                           f"assisted: {'yes' if s.get('assisted') else 'no'}  "
                           f"solved independently: "
                           f"{'yes' if s.get('solved_independently') else 'no'}")
            out.append("")

        msgs = for_slug("messages", slug)
        out.append(f"CHAT ({len(msgs)} turn{'' if len(msgs) == 1 else 's'})")
        if not msgs:
            out.append("    (none recorded)")
        for m in msgs:
            who = "student" if m.get("role") == "user" else "tutor"
            out.append(f"  [{who} - {m.get('phase', '?')} - "
                       f"{_when(m.get('created_at'))}]")
            out.append(_block(m.get("content", ""), "      "))
        out.append("")

        designs = for_slug("designs", slug)
        out.append(f"DESIGN UPLOADS ({len(designs)})")
        if not designs:
            out.append("    (none recorded)")
        for d in designs:
            out.append(f"  round {d.get('round')}  "
                       f"{'approved' if d.get('approved') else 'not approved'}  "
                       f"{d.get('mime', '?')}  {_when(d.get('created_at'))}")
            out.append(f"      image: {_design_link(client, d.get('storage_path'))}")
            if d.get("reviewer_reply"):
                out.append("      reviewer said:")
                out.append(_block(d["reviewer_reply"], "        "))
        out.append("")

        # Newest snapshot of each kind wins: save_graph appends one every time
        # the plan changes, and what is graded is where the student ended up.
        latest = {}
        for g in for_slug("graphs", slug):
            if g.get("graph"):
                latest[g.get("kind")] = g["graph"]
        out += ["PLAN GRAPH (what they said they would do)",
                render_graph(latest.get("plan")), "",
                "CODE GRAPH (what they wrote)",
                render_graph(latest.get("code")), ""]

        out.append(f"CODE SUBMISSIONS ({len(subs)})")
        if not subs:
            out.append("    (none recorded)")
        for row in sorted(subs, key=lambda r: (r.get("chunk_index") or 0,
                                               r.get("attempt") or 0)):
            out.append(f"  step {int(row.get('chunk_index') or 0) + 1}  "
                       f"attempt {row.get('attempt')}  "
                       f"{(row.get('verdict') or '?').upper()}  "
                       f"({row.get('tier') or 'no tier'}, "
                       f"{_when(row.get('created_at'))})")
            out.append("  " + _RULE)
            out.append(_block(row.get("code", ""), "      "))
            out.append("  " + _RULE)
            if row.get("reason"):
                out.append("      grader said: "
                           + " ".join(str(row["reason"]).split())[:400])
            out.append("")
        bodies.append("\n".join(out).rstrip() + "\n")

    pct = percent(completed, len(problems))
    head = [_HEAVY, "MICROTUTOR TRANSCRIPT", _HEAVY,
            f"Student    : {name} <{student['username']}>",
            f"Assignment : {meta.get('name') or assignment_id}",
            f"Generated  : {_when(datetime.now(timezone.utc).isoformat())}", "",
            f"GRADE      : {completed} / {len(problems)} problems completed"
            + (f"  ({pct}%)" if pct is not None else "  (nothing to grade yet)"),
            "", "A problem counts once the student finishes it - every step "
            "passed with their own code.", ""]

    stem = "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-")
    # A blank line between problems, or the last "(none recorded)" of one runs
    # straight into the next problem's rule and the file reads as one block.
    return (f"transcript-{stem or student_id}.txt",
            "\n".join(head) + "\n" + "\n".join(bodies or ["(no problems)"]))


if __name__ == "__main__":
    # The rule that decides a grade, with no database in sight.
    none = tally(4, [])
    assert none == {"total": 4, "solved": 0, "shown": 0, "missed": 4,
                    "attempted": False}, none

    rows = [
        {"chunk_index": 0, "verdict": "correct"},
        {"chunk_index": 1, "verdict": "incorrect"},      # one miss, still open
        {"chunk_index": 2, "verdict": "incorrect"},
        {"chunk_index": 2, "verdict": "incorrect"},      # twice wrong
        {"chunk_index": 3, "verdict": "indeterminate"},  # grader could not say
    ]

    # THE LIVE POLICY: no attempt limit, so nothing is ever shown and a step
    # missed twice is simply still open. This is the case that used to raise
    # TypeError rather than return a grade.
    assert MAX_ATTEMPTS is None, "the answer is never revealed - see sessions.py"
    live = tally(4, rows)
    assert live["solved"] == 1 and live["shown"] == 0, live
    assert live["missed"] == 3, live
    assert live["solved"] + live["shown"] + live["missed"] == live["total"]

    # ...and the same rows under a limit, for the exam mode sessions.py keeps
    # the door open for. Two wrong answers and no right one is a shown step.
    MAX_ATTEMPTS = 2                  # rebinds this module's global, which is
    try:                              # exactly the name tally() reads
        capped = tally(4, rows)
        assert capped["solved"] == 1 and capped["shown"] == 1, capped
        assert capped["missed"] == 2, capped
        assert capped["solved"] + capped["shown"] + capped["missed"] == capped["total"]
    finally:
        MAX_ATTEMPTS = None

    # A wrong answer followed by a right one is solved, not shown. Row order
    # must not decide that, since they arrive unsorted.
    late = tally(1, [{"chunk_index": 0, "verdict": "correct"},
                     {"chunk_index": 0, "verdict": "incorrect"},
                     {"chunk_index": 0, "verdict": "incorrect"}])
    assert late == {"total": 1, "solved": 1, "shown": 0, "missed": 0,
                    "attempted": True}, late

    # A stale or missing step count must never produce a negative "not done",
    # nor a denominator smaller than the work already on record.
    stale = tally(1, [{"chunk_index": i, "verdict": "correct"} for i in range(3)])
    assert stale["total"] == 3 and stale["missed"] == 0, stale
    assert tally(0, [])["total"] == 0

    assert percent(3, 4) == 75 and percent(0, 4) == 0
    assert percent(0, 0) is None, "nothing to grade is not a zero"

    g = {"nodes": [{"id": "n0", "kind": "start", "label": "Start"},
                   {"id": "n1", "kind": "loop", "label": "for each digit"}],
         "edges": [{"src": "n0", "dst": "n1", "label": "then"}]}
    text = render_graph(g)
    assert "for each digit" in text and "n0 -> n1  (then)" in text, text
    assert "(none recorded)" in render_graph(None)
    assert "(none recorded)" in render_graph({"nodes": []})

    assert _block("") == "    (empty)"
    assert _block("a\nb", "  ") == "  a\n  b"
    assert _when(None) == "-" and _when("not-a-date") == "not-a-date"

    print("grades.py self-check OK")
