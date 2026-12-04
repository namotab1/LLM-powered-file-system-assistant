"""Small helpers that build real PDF / DOCX files for the tests."""
from pathlib import Path

from docx import Document
from fpdf import FPDF
from pypdf import PdfWriter


def make_pdf(path: Path, text: str) -> Path:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))
    return path


def make_blank_pdf(path: Path) -> Path:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as handle:
        writer.write(handle)
    return path


def make_encrypted_pdf(path: Path, text_pdf: Path, password: str = "secret") -> Path:
    from pypdf import PdfReader

    writer = PdfWriter()
    for page in PdfReader(str(text_pdf)).pages:
        writer.add_page(page)
    writer.encrypt(password, algorithm="RC4-128")
    with open(path, "wb") as handle:
        writer.write(handle)
    return path


def make_docx(path: Path, paragraphs: list[str], table_rows: list[tuple[str, str]] | None = None) -> Path:
    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=0, cols=2)
        for left, right in table_rows:
            cells = table.add_row().cells
            cells[0].text, cells[1].text = left, right
    document.save(str(path))
    return path
