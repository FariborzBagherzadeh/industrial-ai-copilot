from pathlib import Path

import pytest
from pypdf.errors import PdfReadError
from reportlab.pdfgen import canvas

from industrial_ai_copilot.ingestion.models import DocumentPage
from industrial_ai_copilot.ingestion.pdf_loader import load_pdf


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Create a temporary PDF containing three pages."""
    file_path = tmp_path / "sample.pdf"

    pdf = canvas.Canvas(str(file_path))

    # Page 1
    pdf.drawString(100, 750, "Industrial AI Copilot")
    pdf.showPage()

    # Page 2
    pdf.drawString(100, 750, "Technische Dokumentation")
    pdf.showPage()

    # Page 3: intentionally empty
    pdf.showPage()

    pdf.save()

    return file_path


def test_load_valid_pdf(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert len(pages) == 3
    assert all(isinstance(page, DocumentPage) for page in pages)


def test_page_numbering(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert [page.page_number for page in pages] == [1, 2, 3]


def test_document_name(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert all(page.document_name == "sample.pdf" for page in pages)


def test_text_extraction(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert "Industrial AI Copilot" in pages[0].text
    assert "Technische Dokumentation" in pages[1].text


def test_empty_page(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert pages[2].text == ""


def test_missing_file(tmp_path: Path) -> None:
    file_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        load_pdf(file_path)


def test_invalid_pdf(tmp_path: Path) -> None:
    file_path = tmp_path / "invalid.pdf"
    file_path.write_bytes(b"This is not a valid PDF.")

    with pytest.raises(PdfReadError):
        load_pdf(file_path)
