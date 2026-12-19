import logging
from pathlib import Path

from pypdf.errors import PdfReadError

from industrial_ai_copilot.ingestion.models import DocumentPage
from industrial_ai_copilot.ingestion.pdf_loader import load_pdf


logger = logging.getLogger(__name__)


def load_documents(directory: Path) -> list[DocumentPage]:
    """Load all PDF documents from a directory."""

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    pdf_files = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.casefold(),
    )

    documents: list[DocumentPage] = []

    for file_path in pdf_files:
        try:
            pages = load_pdf(file_path)
            documents.extend(pages)

            logger.info(
                "Loaded %s: %d pages",
                file_path.name,
                len(pages),
            )

        except (PdfReadError, OSError) as exc:
            logger.error(
                "Failed to load %s: %s",
                file_path.name,
                exc,
            )

    logger.info("Total extracted pages: %d", len(documents))

    return documents
