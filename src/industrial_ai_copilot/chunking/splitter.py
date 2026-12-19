import hashlib
import json
import re
from typing import Literal

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.chunking.preprocessing import clean_text
from industrial_ai_copilot.ingestion.models import DocumentPage

Strategy = Literal["fixed", "sentence"]

SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*$")


def validate_parameters(
    chunk_size: int,
    overlap: int,
) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def generate_chunk_id(
    page: DocumentPage,
    start: int,
    end: int,
    text: str,
    strategy: str,
) -> str:
    """Generate a deterministic chunk identifier."""

    payload = json.dumps(
        [
            page.document_name,
            page.page_number,
            start,
            end,
            text,
            strategy,
        ],
        ensure_ascii=False,
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def find_sentence_boundary(
    words: list[str],
    start: int,
    limit: int,
    overlap: int,
) -> int:
    """
    Search backward for a sentence boundary.

    Fall back to the fixed-size limit if no suitable
    sentence boundary is found.
    """

    minimum_end = max(
        start + overlap + 1,
        start + (limit - start) // 2,
    )

    for end in range(limit, minimum_end - 1, -1):
        if SENTENCE_END.search(words[end - 1]):
            return end

    return limit


def chunk_page(
    page: DocumentPage,
    chunk_size: int = 120,
    overlap: int = 20,
    strategy: Strategy = "fixed",
) -> list[DocumentChunk]:
    """Split one document page into searchable chunks."""

    validate_parameters(chunk_size, overlap)

    if strategy not in ("fixed", "sentence"):
        raise ValueError(f"Unknown strategy: {strategy}")

    words = clean_text(page.text).split()

    chunks: list[DocumentChunk] = []

    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        if strategy == "sentence" and end < len(words):
            end = find_sentence_boundary(
                words=words,
                start=start,
                limit=end,
                overlap=overlap,
            )

        text = " ".join(words[start:end])

        chunk_id = generate_chunk_id(
            page=page,
            start=start,
            end=end,
            text=text,
            strategy=strategy,
        )

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_name=page.document_name,
                page_number=page.page_number,
                chunk_index=len(chunks),
                text=text,
                word_start=start,
                word_end=end,
                strategy=strategy,
            )
        )

        if end == len(words):
            break

        start = end - overlap

    return chunks


def chunk_documents(
    documents: list[DocumentPage],
    chunk_size: int = 120,
    overlap: int = 20,
    strategy: Strategy = "fixed",
) -> list[DocumentChunk]:
    """Chunk all extracted document pages."""

    validate_parameters(chunk_size, overlap)

    if strategy not in ("fixed", "sentence"):
        raise ValueError(f"Unknown strategy: {strategy}")

    chunks: list[DocumentChunk] = []

    for document in documents:
        page_chunks = chunk_page(
            page=document,
            chunk_size=chunk_size,
            overlap=overlap,
            strategy=strategy,
        )

        chunks.extend(page_chunks)

    return chunks
