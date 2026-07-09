"""
convert_to_pdf.py
Converts all markdown documentation in the 8 SmartBridge phases to PDF format.
"""

import os
import re
import unicodedata

from fpdf import FPDF

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PHASE_DIRS = [
    "1. Brainstorming & Ideation",
    "2. Requirement Analysis",
    "3. Project Design Phase",
    "4. Project Planning Phase",
    "5. Project Development Phase",
    "6.Project Testing",
    "7.Project Documentation",
    "8.Project Demonstration",
]


def latinize(text):
    result = []
    for ch in text:
        if ord(ch) < 256:
            result.append(ch)
        elif ch == '\u2022':
            result.append('-')
        elif ch == '\u2018' or ch == '\u2019':
            result.append("'")
        elif ch == '\u201c' or ch == '\u201d':
            result.append('"')
        elif ch == '\u2013' or ch == '\u2014':
            result.append('-')
        elif ch == '\u2026':
            result.append('...')
        elif ch == '\u2714' or ch == '\u2713':
            result.append('[V]')
        elif ch == '\u2716' or ch == '\u2718':
            result.append('[X]')
        elif ch == '\u2b50':
            result.append('*')
        elif ch in '\u2190\u2191\u2192\u2193':
            result.append('->')
        elif ch == '\u25b6':
            result.append('>')
        elif ch == '\u25c0':
            result.append('<')
        elif ch == '\u25cf':
            result.append('o')
        elif ord(ch) >= 128:
            result.append(' ')
        else:
            result.append(ch)
    return ''.join(result)


class PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "Credit Card Approval Prediction System", align="C", new_x="LMARGIN", new_y="NEXT")
        self.line(10, 14, 200, 14)
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, text, size=16):
        self.set_font("Helvetica", "B", size)
        self.set_text_color(21, 101, 192)
        self.multi_cell(0, 10, latinize(text))
        self.ln(3)

    def body_text(self, text):
        self.set_font("Helvetica", "", 11)
        self.set_text_color(33, 33, 33)
        self.multi_cell(0, 6, latinize(text))
        self.ln(2)

    def bullet(self, text, indent=10):
        self.set_x(self.l_margin + indent)
        self.set_font("Helvetica", "", 11)
        self.set_text_color(33, 33, 33)
        self.multi_cell(0, 6, f"  -  {latinize(text)}")
        self.ln(1)

    def code_text(self, code):
        self.set_font("Courier", "", 8)
        self.set_fill_color(240, 240, 240)
        self.set_text_color(50, 50, 50)
        for line in code.split("\n"):
            txt = latinize(line)
            if not txt.strip():
                self.ln(4)
                continue
            # Truncate long lines to fit page
            max_chars = 85
            while len(txt) > max_chars:
                self.cell(0, 4, txt[:max_chars], fill=True)
                self.ln()
                txt = txt[max_chars:]
            self.cell(0, 4, txt, fill=True)
            self.ln()
        self.ln(2)


def parse_md(md_text):
    lines = md_text.split("\n")
    blocks = []
    in_code = False
    code_buf = []
    in_table = False
    table_buf = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                blocks.append(("code", "\n".join(code_buf)))
                code_buf = []
            in_code = not in_code
            continue
        if in_code:
            code_buf.append(line)
            continue

        if in_table:
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = [c.strip() for c in stripped.split("|") if c.strip()]
                if cells:
                    table_buf.append(cells)
                continue
            else:
                if table_buf:
                    blocks.append(("table", table_buf))
                    table_buf = []
                in_table = False

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.split("|") if c.strip()]
            if cells:
                in_table = True
                table_buf = [cells]
            continue

        if not stripped or stripped.startswith("|---") or stripped.startswith("|:-"):
            continue

        if stripped.startswith("# "):
            blocks.append(("title", stripped[2:]))
        elif stripped.startswith("## "):
            blocks.append(("h2", stripped[3:]))
        elif stripped.startswith("### "):
            blocks.append(("h3", stripped[4:]))
        elif stripped.startswith("- ") or stripped.startswith("* "):
            blocks.append(("bullet", stripped[2:]))
        elif stripped:
            blocks.append(("text", stripped))
        else:
            blocks.append(("spacer", ""))

    if in_code and code_buf:
        blocks.append(("code", "\n".join(code_buf)))
    if in_table and table_buf:
        blocks.append(("table", table_buf))

    return blocks


def convert_md_to_pdf(md_path, pdf_path):
    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    pdf = PDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    blocks = parse_md(md_text)
    for btype, bdata in blocks:
        try:
            if btype == "title":
                pdf.section_title(bdata, 16)
            elif btype == "h2":
                pdf.section_title(bdata, 14)
            elif btype == "h3":
                pdf.section_title(bdata, 12)
            elif btype == "bullet":
                pdf.bullet(bdata)
            elif btype == "text":
                pdf.body_text(bdata)
            elif btype == "spacer":
                pdf.ln(3)
            elif btype == "code":
                pdf.code_text(bdata)
            elif btype == "table":
                for i, row in enumerate(bdata):
                    fill = (i == 0)
                    pdf.set_font("Helvetica", "B" if fill else "", 9)
                    col_w = (pdf.w - 2 * pdf.l_margin) / len(row)
                    if fill:
                        pdf.set_fill_color(21, 101, 192)
                        pdf.set_text_color(255, 255, 255)
                    else:
                        pdf.set_fill_color(245, 247, 250)
                        pdf.set_text_color(33, 33, 33)
                    for cell in row:
                        pdf.cell(col_w, 7, latinize(cell), border=1, fill=fill, align="C")
                    pdf.ln()
                pdf.ln(3)
        except Exception:
            pass  # skip problematic blocks

    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    pdf.output(pdf_path)
    print(f"  {os.path.basename(pdf_path)}")


def main():
    print("Converting markdown to PDF...")
    count = 0
    for phase_dir in PHASE_DIRS:
        full_path = os.path.join(BASE_DIR, phase_dir)
        if not os.path.isdir(full_path):
            continue
        for fname in sorted(os.listdir(full_path)):
            if fname.endswith(".md"):
                md_path = os.path.join(full_path, fname)
                pdf_name = fname[:-3] + ".pdf"
                pdf_path = os.path.join(full_path, pdf_name)
                convert_md_to_pdf(md_path, pdf_path)
                count += 1
    print(f"\nDone! {count} PDF files created.")


if __name__ == "__main__":
    main()
