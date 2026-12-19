from dataclasses import dataclass

from industrial_ai_copilot.chunking.models import DocumentChunk


@dataclass
class SearchResult:
    chunk: DocumentChunk
    score: float
    rank: int
