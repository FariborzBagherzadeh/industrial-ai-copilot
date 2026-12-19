from pathlib import Path

from industrial_ai_copilot.ingestion.models import DocumentPage
from industrial_ai_copilot.ingestion.storage import (
    read_documents,
    save_documents,
)


def test_save_and_read_documents(tmp_path: Path) -> None:
    documents = [
        DocumentPage(
            document_name="manual.pdf",
            page_number=1,
            text="Industrial automation",
        ),
        DocumentPage(
            document_name="handbuch.pdf",
            page_number=2,
            text="Überprüfung der Maschine",
        ),
    ]

    output_path = tmp_path / "documents.json"

    save_documents(documents, output_path)

    assert output_path.exists()
    assert read_documents(output_path) == documents


def test_preserve_german_characters(tmp_path: Path) -> None:
    documents = [
        DocumentPage(
            document_name="handbuch.pdf",
            page_number=1,
            text="Größe, Qualität und Überwachung",
        )
    ]

    output_path = tmp_path / "documents.json"

    save_documents(documents, output_path)

    content = output_path.read_text(encoding="utf-8")

    assert "Größe" in content
    assert "Qualität" in content
    assert "Überwachung" in content


def test_create_output_directory(tmp_path: Path) -> None:
    output_path = tmp_path / "processed" / "documents.json"

    save_documents([], output_path)

    assert output_path.exists()
    assert read_documents(output_path) == []
