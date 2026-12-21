from dataclasses import dataclass


@dataclass
class DocumentChunk:
    chunk_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    word_start: int
    word_end: int
    strategy: str
