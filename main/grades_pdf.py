"""
grades_pdf.py - the "Download grades" PDF: each student's grade, and every
question's steps under it.

Drawing only. The numbers come from grades.question_grades, which uses the
same rules as the grade sheet, so the PDF cannot disagree with the screen.
Colours are the site's own (frontend/tokens.css).
"""
import unicodedata
from datetime import datetime, timezone

from fpdf import FPDF

INK, MUTED, LINE = (65, 51, 51), (106, 86, 80), (226, 208, 185)
BAND, ACCENT = (241, 228, 211), (185, 74, 53)
STATUS = {"completed": (47, 107, 79), "in progress": (138, 90, 19),
          "not started": (119, 98, 90)}

BAND_H, ROW_H, GAP = 10.0, 5.8, 5.0     # mm: student header, question row, space after


def _latin1(text) -> str:
    """The PDF's built-in Helvetica covers Latin-1 only and fpdf2 raises on
    anything else, so one name outside it would fail the whole class's file.
    A letter outside Latin-1 drops to its base letter where it has one
    (Ő -> O), else becomes '?'. The email beside every name is plain ASCII, so
    every student stays identifiable."""
    # ponytail: no embedded Unicode font; add_font() a bundled TTF if non-Latin names show up
    return "".join(
        c if ord(c) < 256 else
        unicodedata.normalize("NFKD", c).encode("latin-1", "ignore").decode("latin-1") or "?"
        for c in str(text or ""))


def _fit(pdf: FPDF, text: str, width: float) -> str:
    """Cut text to `width` mm with an ellipsis, so a long title or name never
    runs into the column beside it."""
    if pdf.get_string_width(text) <= width:
        return text
    while text and pdf.get_string_width(text + "...") > width:
        text = text[:-1]
    return text + "..."


class _Sheet(FPDF):
    def __init__(self, heading: str):
        super().__init__(format="letter")
        self.heading = heading
        self.set_margins(18, 16, 18)
        self.set_auto_page_break(True, margin=18)
        self.set_title(heading)
        self.set_creator("ACADIA")

    def header(self):
        if self.page_no() == 1:
            return                       # page one carries the full title block
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, self.heading, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*LINE)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(6)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="C")


def _student(pdf: FPDF, st: dict) -> None:
    W, x, y = pdf.epw, pdf.l_margin, pdf.get_y()

    # Header band: name and email on the left, the grade on the right.
    pdf.set_fill_color(*BAND)
    pdf.rect(x, y, W, BAND_H, style="F")
    grade = f"{st['completed']} / {st['total']}"
    pct = "" if st["percent"] is None else f"   {st['percent']}%"
    pdf.set_font("Helvetica", "", 9)
    pct_w = pdf.get_string_width(pct)
    pdf.set_font("Helvetica", "B", 12)
    grade_w = pdf.get_string_width(grade)
    right = grade_w + pct_w + 6

    pdf.set_xy(x + 3, y)
    pdf.set_text_color(*INK)
    pdf.set_font("Helvetica", "B", 11)
    name = _fit(pdf, _latin1(st["name"]), W * 0.5)
    pdf.cell(pdf.get_string_width(name) + 3, BAND_H, name)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*MUTED)
    room = x + W - right - pdf.get_x()
    pdf.cell(room, BAND_H, _fit(pdf, _latin1(st["username"]), room))

    pdf.set_xy(x, y)
    pdf.cell(W - 3, BAND_H, pct, align="R")
    pdf.set_xy(x, y)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*INK)
    pdf.cell(W - 3 - pct_w, BAND_H, grade, align="R")
    pdf.set_xy(x, y + BAND_H)

    # One row per question: number, title, status, steps.
    num_w, status_w, steps_w = 12, 26, 28
    title_w = W - num_w - status_w - steps_w - 3
    pdf.set_draw_color(*LINE)
    for i, q in enumerate(st["questions"], 1):
        row_y = pdf.get_y()
        pdf.set_x(x + 3)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*ACCENT)
        pdf.cell(num_w, ROW_H, f"Q{i}")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*INK)
        pdf.cell(title_w, ROW_H, _fit(pdf, _latin1(q["title"]), title_w - 2))
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(*STATUS.get(q["status"], MUTED))
        pdf.cell(status_w, ROW_H, q["status"].capitalize())
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(*INK)
        pdf.cell(steps_w - 3, ROW_H, f"{q['solved']} / {q['steps']} steps", align="R",
                 new_x="LMARGIN", new_y="NEXT")
        if i < len(st["questions"]):
            pdf.line(x + 3, row_y + ROW_H, x + W - 3, row_y + ROW_H)
    pdf.line(x, pdf.get_y(), x + W, pdf.get_y())
    pdf.ln(GAP)


def grades_pdf(data: dict, generated: datetime | None = None) -> tuple[str, bytes]:
    """(filename, PDF bytes) for grades.question_grades(...)."""
    title = _latin1(data["assignment"])
    when = (generated or datetime.now(timezone.utc)).strftime("%d %b %Y, %H:%M UTC")
    pdf = _Sheet(f"{title} - grades")
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*INK)
    pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
    n, probs = len(data["students"]), data["problems"]
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*MUTED)
    pdf.cell(0, 6, f"Grades  \u00b7  {n} student{'s' * (n != 1)}  \u00b7  "
                   f"{probs} problem{'s' * (probs != 1)}  \u00b7  generated {when}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.multi_cell(0, 4.5, f"The grade is the number of problems completed, out of the {probs} "
                           "in the assignment. A problem is completed once every step of it "
                           "passes with the student's own code. Under each student, every "
                           "question shows the steps they passed out of the steps they were given.",
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*LINE)
    pdf.line(pdf.l_margin, pdf.get_y() + 3, pdf.w - pdf.r_margin, pdf.get_y() + 3)
    pdf.ln(8)

    if not probs:
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(*INK)
        pdf.cell(0, 8, "No problem in this assignment is ready yet, so there is nothing to grade.")
    elif not n:
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(*INK)
        pdf.cell(0, 8, "No students yet.")
    for st in data["students"]:
        # Keep a student's block on one page - unless it is taller than a page.
        need = BAND_H + ROW_H * len(st["questions"]) + GAP
        if pdf.get_y() + need > pdf.page_break_trigger and need < pdf.eph:
            pdf.add_page()
        _student(pdf, st)

    stem = "-".join(filter(None, "".join(
        c if c.isalnum() else " " for c in title.lower()).split()))
    return f"{stem or 'assignment'}-grades.pdf", bytes(pdf.output())
