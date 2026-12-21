import json
from pathlib import Path

from industrial_ai_copilot.chunking.models import DocumentChunk


def read_chunks(file_path: Path) -> list[DocumentChunk]:
    """Load previously generated document chunks."""

    with file_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    return [DocumentChunk(**record) for record in records]
