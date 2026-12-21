from pathlib import Path

from pypdf import PdfReader

from industrial_ai_copilot.ingestion.models import DocumentPage


def load_pdf(file_path: Path) -> list[DocumentPage]:
    """
    Extract text and metadata from every page of a PDF document.

    Args:
        file_path: Path to the PDF document.

    Returns:
        A list of DocumentPage objects.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        PdfReadError: If the PDF file cannot be parsed.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"The specified file '{file_path}' does not exist.")

    reader = PdfReader(file_path)
    document_name = file_path.name
    pages: list[DocumentPage] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        pages.append(
            DocumentPage(
                document_name=document_name,
                page_number=page_number,
                text=text,
            )
        )

    return pages
