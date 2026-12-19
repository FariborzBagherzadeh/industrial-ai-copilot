from pathlib import Path

import pytest
from pypdf import PdfWriter

from industrial_ai_copilot.ingestion.batch_loader import load_documents


def create_pdf(file_path: Path, num_pages: int = 1) -> None:
    writer = PdfWriter()

    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)

    with file_path.open("wb") as file:
        writer.write(file)


def test_load_multiple_documents(tmp_path: Path) -> None:
    create_pdf(tmp_path / "first.pdf", num_pages=2)
    create_pdf(tmp_path / "second.pdf", num_pages=3)

    documents = load_documents(tmp_path)

    assert len(documents) == 5


def test_empty_directory(tmp_path: Path) -> None:
    assert load_documents(tmp_path) == []


def test_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")


def test_corrupted_pdf(tmp_path: Path) -> None:
    create_pdf(tmp_path / "valid.pdf")

    (tmp_path / "invalid.pdf").write_bytes(b"Invalid PDF")

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].document_name == "valid.pdf"


def test_ignore_non_pdf_files(tmp_path: Path) -> None:
    create_pdf(tmp_path / "valid.pdf")
    (tmp_path / "notes.txt").write_text("Ignore me")

    documents = load_documents(tmp_path)

    assert len(documents) == 1


def test_uppercase_extension(tmp_path: Path) -> None:
    create_pdf(tmp_path / "sample.PDF")

    assert len(load_documents(tmp_path)) == 1
