"""test_grade_is_problems_completed.py - the grade is problems finished (4 Dec).

THE REPORT. Students' dashboards said HW4 was complete; the instructor's grade
sheet did not. Measured on the live class: 41 of 50 had finished every problem
and the sheet showed ONE of them at 100%. Three causes, all in counting:

  * the sheet read 1000 of HW4's 1751 submissions - the database returns at
    most 1000 rows a request, and the sheet asked once;
  * one answer that passed several steps is saved as ONE row, so a student who
    wrote the whole function at step 1 got credit for step 1 only;
  * students served a shorter split were graded out of the longest one.

THE RULE NOW (Sanan): the grade is problems completed over problems in the
assignment - 4 problems, 4 completed, 4 / 4 - the same total for everyone, and
"completed" means what it means on the student's own page.

REAL: main/grades.py, main/report.py, main/archive.student_history and
main/student_progress.py, end to end. FAKED: the database - a stand-in that,
like PostgREST, returns AT MOST 1000 rows per request, whatever is asked.
"""
import pytest

CAP = 1000          # what PostgREST returns per request, at most


class _Q:
    def __init__(self, rows):
        self.rows, self.filters, self.orders, self.window = rows, [], [], None

    def select(self, *_a, **_k):
        return self

    def eq(self, col, val):
        self.filters.append(lambda r: r.get(col) == val)
        return self

    def in_(self, col, vals):
        self.filters.append(lambda r: r.get(col) in vals)
        return self

    def order(self, col, desc=False):
        self.orders.append((col, desc))
        return self

    def range(self, start, end):
        self.window = (start, end)
        return self

    def limit(self, n):
        self.window = (0, n - 1)
        return self

    def execute(self):
        rows = [r for r in self.rows if all(f(r) for f in self.filters)]
        for col, desc in reversed(self.orders):
            rows.sort(key=lambda r: str(r.get(col) or ""), reverse=desc)
        if self.window:
            rows = rows[self.window[0]:self.window[1] + 1]
        return type("R", (), {"data": rows[:CAP]})()


class FakeDB:
    def __init__(self, tables):
        self.tables = tables

    def table(self, name):
        return _Q(self.tables.get(name, []))


def _problem(slug, order):
    return {"slug": slug, "title": slug.upper(), "description": "d", "solution": "def f():\n    return 1",
            "ready": True, "assignment_id": "hw4", "context": None, "group_order": 0, "member_order": order}


def _student(sid, last):
    return {"id": sid, "username": f"{sid}@psu.edu", "first_name": sid, "last_name": last, "role": "student"}


def _session(sid, student, slug, chunks, done):
    return {"session_id": sid, "student_id": student, "slug": slug, "total_chunks": chunks,
            "started_at": "2026-11-10T10:00:00+00:00",
            "completed_at": "2026-11-10T11:00:00+00:00" if done else None,
            "solved_independently": done}


def _sub(i, student, slug, step, verdict, session):
    return {"id": i, "session_id": session, "student_id": student, "slug": slug,
            "chunk_index": step, "verdict": verdict, "created_at": f"2026-11-10T10:{i % 60:02d}:00+00:00"}


@pytest.fixture
def db():
    """Four problems. Ana finished three - one of them (`put`) with a single
    answer that passed both its steps - and is part way through the fourth.
    Ben was served a SHORTER split of `get` and finished everything. Cy did
    steps of two problems and finished none. Dee finished `get` long ago,
    recorded only in `solved`."""
    probs = [_problem(s, i) for i, s in enumerate(["put", "get", "update", "clear"])]
    sessions = [
        _session("s-ana-put", "ana", "put", 2, True),
        _session("s-ana-get", "ana", "get", 3, True),
        _session("s-ana-upd", "ana", "update", 2, True),
        _session("s-ana-clr", "ana", "clear", 3, False),
        _session("s-ben-put", "ben", "put", 2, True),
        _session("s-ben-get", "ben", "get", 2, True),            # shorter split
        _session("s-ben-upd", "ben", "update", 2, True),
        _session("s-ben-clr", "ben", "clear", 3, True),
        _session("s-cy-put", "cy", "put", 2, False),
        _session("s-cy-get", "cy", "get", 3, False),
    ]
    subs = [
        _sub(1, "ana", "put", 0, "correct", "s-ana-put"),        # covered steps 1 AND 2
        _sub(2, "ana", "get", 0, "correct", "s-ana-get"),
        _sub(3, "ana", "get", 1, "correct", "s-ana-get"),
        _sub(4, "ana", "get", 2, "correct", "s-ana-get"),
        _sub(5, "ana", "update", 0, "correct", "s-ana-upd"),
        _sub(6, "ana", "update", 1, "correct", "s-ana-upd"),
        _sub(7, "ana", "clear", 0, "correct", "s-ana-clr"),
        _sub(8, "cy", "put", 0, "correct", "s-cy-put"),
        _sub(9, "cy", "get", 0, "correct", "s-cy-get"),
        _sub(10, "cy", "get", 1, "correct", "s-cy-get"),
    ]
    n = 11
    for sid, slug, k in (("s-ben-put", "put", 2), ("s-ben-get", "get", 2),
                         ("s-ben-upd", "update", 2), ("s-ben-clr", "clear", 3)):
        for step in range(k):
            subs.append(_sub(n, "ben", slug, step, "correct", sid))
            n += 1
    return FakeDB({
        "assignments": [{"id": "hw4", "name": "Homework 4", "published": True,
                         "created_at": "2026-11-01T00:00:00+00:00"}],
        "problems": probs,
        "students": [_student("ana", "A"), _student("ben", "B"), _student("cy", "C"), _student("dee", "D")],
        "mt_sessions": sessions, "mt_submissions": subs,
        "solved": [{"id": 1, "student_id": "dee", "problem_slug": "get"}],
    })


def _sheet(db):
    from main import grades
    return {r["student_id"]: r for r in grades.grade_sheet(db, "hw4")["students"]}


def test_the_grade_is_problems_completed_over_problems(db):
    rows = _sheet(db)
    got = {k: (r["completed"], r["total"], r["percent"]) for k, r in rows.items()}
    assert got == {"ana": (3, 4, 75), "ben": (4, 4, 100), "cy": (0, 4, 0), "dee": (1, 4, 25)}, got


def test_the_total_is_the_same_for_everyone(db):
    """Ben was served a two-step `get`, Ana a three-step one. Neither changes
    what the grade is out of."""
    assert {r["total"] for r in _sheet(db).values()} == {4}


def test_steps_done_on_an_unfinished_problem_do_not_count(db):
    assert _sheet(db)["cy"]["completed"] == 0
    assert _sheet(db)["cy"]["in_progress"] == 2 and _sheet(db)["cy"]["not_started"] == 2


def test_states_still_say_who_sent_code(db):
    rows = _sheet(db)
    assert {k: r["status"] for k, r in rows.items()} == \
        {"ana": "submitted", "ben": "submitted", "cy": "submitted", "dee": "submitted"}


def test_every_row_is_read_past_the_1000_row_cap(db):
    """Ewa opened 1100 problems' worth of sessions that sort AHEAD of her one
    finished session, and sent 1100 answers ahead of Fin's only one. Read once,
    the sheet never sees Ewa's finish or that Fin sent anything at all."""
    db.tables["students"] += [_student("ewa", "E"), _student("fin", "F")]
    db.tables["mt_sessions"] += [_session(f"a-{i:04d}", "ewa", "clear", 3, False) for i in range(1100)]
    db.tables["mt_sessions"].append(_session("z-ewa-put", "ewa", "put", 2, True))
    db.tables["mt_submissions"] += [_sub(10_000 + i, "ewa", "clear", 0, "incorrect", "a-0000")
                                    for i in range(1100)]
    db.tables["mt_submissions"].append(_sub(99_999, "fin", "get", 0, "incorrect", "z-fin"))
    rows = _sheet(db)
    assert rows["ewa"]["completed"] == 1, "a finish past row 1000 must still count"
    assert rows["fin"]["status"] == "submitted", "code sent past row 1000 is still sent"
    assert rows["ana"]["completed"] == 3


def test_the_students_own_page_and_the_grade_sheet_agree(db, monkeypatch):
    """The complaint itself: the student's dashboard said complete, the
    instructor's sheet did not. The same records must give the same count."""
    from main import student_progress
    monkeypatch.setattr(student_progress, "step_counts", lambda *a, **k: {})
    rows = _sheet(db)
    for sid, row in rows.items():
        mine = student_progress.progress_snapshot(db, sid)
        hw4 = next(a for a in mine["assignments"] if a["id"] == "hw4")
        assert (hw4["completed"], hw4["problems"]) == (row["completed"], row["total"]), sid


def test_the_transcript_grades_the_same_way(db, monkeypatch):
    from main import grades
    monkeypatch.setattr(grades, "step_counts", lambda *a, **k: {})
    _name, text = grades.transcript(db, "hw4", "ana")
    assert "GRADE      : 3 / 4 problems completed  (75%)" in text, text[:600]
    put = text.split("PROBLEM 1 of 4")[1].split("PROBLEM 2 of 4")[0]
    assert "Completed: yes" in put
    assert "2 total | 2 solved" in put, "the step the first answer also passed is credited"


def test_the_report_grades_the_same_way(db, monkeypatch):
    from main import report
    monkeypatch.setattr(report, "step_counts", lambda *a, **k: {})
    record = report.gather(db, "hw4")
    grades = {s["student"]["id"]: (s["grade"]["completed"], s["grade"]["total"])
              for s in record["students"]}
    assert grades == {"ana": (3, 4), "ben": (4, 4), "cy": (0, 4), "dee": (1, 4)}, grades
    _f, html = report.render_html(record, "class")
    assert "Problems completed, whole class" in html and "8 / 16" in html
    _f, html = report.render_html({**record, "students": [s for s in record["students"]
                                                          if s["student"]["id"] == "ana"]}, "student")
    assert "3 / 4 problems completed" in html


def test_a_students_record_is_read_past_the_1000_row_cap(db):
    """student_history feeds the transcript, the report and a student's
    reopened problem. 1200 chat turns must all come back, once each."""
    from main.archive import student_history
    db.tables["mt_messages"] = [{"id": i, "student_id": "ana", "slug": "put", "role": "user",
                                 "content": str(i), "created_at": "2026-11-10T10:00:00+00:00"}
                                for i in range(1200)]
    got = student_history(db, "ana")["messages"]
    assert sorted(m["id"] for m in got) == list(range(1200))


# ── the grades PDF: numbers only (18 Dec) ───────────────────────────────────
#
# Daksh: the class report has EVERYTHING and is not feasible to load when all
# that is needed is each student's grade, and each question's under it - as a
# PDF. The numbers must be exactly what the sheet, the transcript and the
# report say.

def _grades(db):
    from main import grades
    return grades.question_grades(db, "hw4")


def _pdf_text(blob: bytes) -> str:
    """The text drawn on every page, read back out of the PDF itself."""
    import re
    import zlib
    out = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", blob, re.S):
        try:
            out.append(zlib.decompress(m.group(1)).decode("latin-1"))
        except zlib.error:
            pass
    # fpdf2 writes the page total ("of {nb}") as its own piece; rejoin it.
    return "\n".join(re.findall(r"\((.*?)\) ?Tj", "\n".join(out))).replace(" of \n", " of ")


def test_each_grade_then_each_question(db):
    got = {s["username"]: (f"{s['completed']}/{s['total']}",
                           [(q["title"], q["solved"], q["steps"], q["status"]) for q in s["questions"]])
           for s in _grades(db)["students"]}
    assert got == {
        # One answer passed both of put's steps: credited 2/2, as the sheet does.
        "ana@psu.edu": ("3/4", [("PUT", 2, 2, "completed"), ("GET", 3, 3, "completed"),
                                ("UPDATE", 2, 2, "completed"), ("CLEAR", 1, 3, "in progress")]),
        # Ben was served a two-step get: graded out of HIS steps, not Ana's three.
        "ben@psu.edu": ("4/4", [("PUT", 2, 2, "completed"), ("GET", 2, 2, "completed"),
                                ("UPDATE", 2, 2, "completed"), ("CLEAR", 3, 3, "completed")]),
        "cy@psu.edu": ("0/4", [("PUT", 1, 2, "in progress"), ("GET", 2, 3, "in progress"),
                               ("UPDATE", 0, 2, "not started"), ("CLEAR", 0, 3, "not started")]),
        # Finished get long ago, recorded only in `solved`, never a session.
        "dee@psu.edu": ("1/4", [("PUT", 0, 2, "not started"), ("GET", 3, 3, "completed"),
                                ("UPDATE", 0, 2, "not started"), ("CLEAR", 0, 3, "not started")]),
    }


def test_the_grades_agree_with_the_grade_sheet(db):
    """Past the 1000-row cap too - the bug the 4 Dec fix was for."""
    db.tables["students"] += [_student("ewa", "E")]
    db.tables["mt_sessions"] += [_session(f"a-{i:04d}", "ewa", "clear", 3, False) for i in range(1100)]
    db.tables["mt_sessions"].append(_session("z-ewa-put", "ewa", "put", 2, True))
    mine = {s["username"]: (s["completed"], s["total"]) for s in _grades(db)["students"]}
    sheet = {f"{sid}@psu.edu": (r["completed"], r["total"]) for sid, r in _sheet(db).items()}
    assert mine == sheet


def test_the_grades_leave_out_instructors(db):
    db.tables["students"].append({**_student("prof", "P"), "role": "teacher"})
    assert "prof@psu.edu" not in {s["username"] for s in _grades(db)["students"]}


def test_the_pdf_says_what_the_numbers_say(db):
    from main.grades_pdf import grades_pdf
    name, blob = grades_pdf(_grades(db))
    assert name == "homework-4-grades.pdf" and blob.startswith(b"%PDF-")
    text = _pdf_text(blob)
    for line in ("Homework 4", "ana A", "ana@psu.edu", "3 / 4", "75%", "Q4", "CLEAR",
                 "In progress", "1 / 3 steps", "dee D", "Completed", "Page 1 of 1"):
        assert line in text, (line, text[:400])


def test_a_whole_class_paginates_and_no_name_breaks_it(db):
    """Sixty students over several pages, a name Helvetica cannot draw, and a
    title too long for its column: the file still builds, every student is in
    it, and every page says which page of how many."""
    from main.grades_pdf import grades_pdf
    data = _grades(db)
    one = data["students"][0]
    data["students"] = [{**one, "name": f"Student {i}", "username": f"s{i}@psu.edu"} for i in range(58)]
    data["students"] += [{**one, "name": "\u0141ukasz \u0150rs \u674e\u96f7", "username": "lz@psu.edu"},
                         {**one, "questions": [{**one["questions"][0], "title": "x" * 300}]}]
    _name, blob = grades_pdf(data)
    text = _pdf_text(blob)
    pages = blob.count(b"/Type /Page\n") or blob.count(b"/Type /Page ")
    assert pages > 3, pages
    assert all(f"s{i}@psu.edu" in text for i in range(58))
    assert "?ukasz Ors ??" in text, "unknown letters degrade, they do not crash the class's file"
    assert f"Page {pages} of {pages}" in text
    assert "xxx..." in text


def test_with_nothing_ready_the_pdf_says_so(db):
    from main.grades_pdf import grades_pdf
    db.tables["problems"] = []
    data = _grades(db)
    assert data["students"] == []
    assert "nothing to grade" in _pdf_text(grades_pdf(data)[1])


def test_only_an_instructor_can_download_the_grades(db, monkeypatch):
    from fastapi.testclient import TestClient
    from frontend import api_server
    from main import auth
    monkeypatch.setattr(auth, "SESSION_SECRET", "test-secret-not-a-real-key")
    monkeypatch.setattr(auth, "ALLOWED_EMAILS", frozenset())
    monkeypatch.setattr(api_server, "_SB", db)
    c = TestClient(api_server.app)
    url = "/teacher/assignments/hw4/grades/download"

    assert c.get(url).status_code == 401
    c.cookies.set(auth.SESSION_COOKIE, auth.issue_session(_student("ana", "A")))
    assert c.get(url).status_code == 403
    c.cookies.set(auth.SESSION_COOKIE, auth.issue_session({**_student("prof", "P"), "role": "teacher"}))
    r = c.get(url)
    assert r.status_code == 200
    assert r.headers["content-disposition"] == 'attachment; filename="homework-4-grades.pdf"'
    assert r.headers["content-type"] == "application/pdf"
    assert "ana A" in _pdf_text(r.content)
