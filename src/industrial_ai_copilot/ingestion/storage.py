import json
from dataclasses import asdict
from pathlib import Path

from industrial_ai_copilot.ingestion.models import DocumentPage


def save_documents(
    documents: list[DocumentPage],
    output_path: Path,
) -> None:
    """Save document pages to a JSON file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = [asdict(document) for document in documents]

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2,
        )


def read_documents(file_path: Path) -> list[DocumentPage]:
    """Load document pages from a JSON file."""

    with file_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    return [DocumentPage(**record) for record in records]
