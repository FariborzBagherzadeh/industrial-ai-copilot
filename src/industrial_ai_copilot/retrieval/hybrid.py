from dataclasses import dataclass
from typing import Protocol

from industrial_ai_copilot.retrieval.models import SearchResult


class Retriever(Protocol):
    """Common interface for retrieval engines."""

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]: ...


@dataclass
class HybridSearchResult(SearchResult):
    """Fused result with original retrieval diagnostics."""

    bm25_rank: int | None
    semantic_rank: int | None

    bm25_score: float | None
    semantic_score: float | None


def build_rank_map(
    results: list[SearchResult],
) -> dict[str, tuple[int, SearchResult]]:
    """Map unique chunk IDs to their ranking positions."""

    rank_map = {}

    for rank, result in enumerate(results, start=1):
        chunk_id = result.chunk.chunk_id

        rank_map.setdefault(
            chunk_id,
            (rank, result),
        )

    return rank_map


def reciprocal_rank_fusion(
    bm25_results: list[SearchResult],
    semantic_results: list[SearchResult],
    top_k: int = 5,
    rank_constant: int = 60,
) -> list[HybridSearchResult]:
    """Combine two ranked result lists using RRF."""

    if rank_constant < 1:
        raise ValueError("rank_constant must be at least one")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    bm25_map = build_rank_map(bm25_results)
    semantic_map = build_rank_map(semantic_results)

    all_chunk_ids = bm25_map.keys() | semantic_map.keys()

    fused_results = []

    for chunk_id in all_chunk_ids:
        bm25_entry = bm25_map.get(chunk_id)
        semantic_entry = semantic_map.get(chunk_id)

        score = 0.0

        bm25_rank = None
        semantic_rank = None

        bm25_score = None
        semantic_score = None

        if bm25_entry is not None:
            bm25_rank, result = bm25_entry
            bm25_score = result.score

            score += 1.0 / (rank_constant + bm25_rank)

        if semantic_entry is not None:
            semantic_rank, result = semantic_entry
            semantic_score = result.score

            score += 1.0 / (rank_constant + semantic_rank)

        source_entry = bm25_entry or semantic_entry

        chunk = source_entry[1].chunk

        fused_results.append(
            HybridSearchResult(
                chunk=chunk,
                score=score,
                rank=0,
                bm25_rank=bm25_rank,
                semantic_rank=semantic_rank,
                bm25_score=bm25_score,
                semantic_score=semantic_score,
            )
        )

    fused_results.sort(
        key=lambda result: (
            -result.score,
            result.chunk.chunk_id,
        )
    )

    final_results = fused_results[:top_k]

    for rank, result in enumerate(
        final_results,
        start=1,
    ):
        result.rank = rank

    return final_results


class HybridRetriever:
    """Combine lexical and semantic retrieval."""

    def __init__(
        self,
        bm25_retriever: Retriever,
        semantic_retriever: Retriever,
        candidate_k: int = 20,
        rank_constant: int = 60,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")

        if rank_constant < 1:
            raise ValueError("rank_constant must be at least one")

        self.bm25_retriever = bm25_retriever
        self.semantic_retriever = semantic_retriever

        self.candidate_k = candidate_k
        self.rank_constant = rank_constant

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[HybridSearchResult]:
        """Retrieve and fuse candidates."""

        if not 1 <= top_k <= self.candidate_k:
            raise ValueError("top_k must be between 1 and candidate_k")

        if not query.strip():
            return []

        bm25_results = self.bm25_retriever.search(
            query,
            top_k=self.candidate_k,
        )

        semantic_results = self.semantic_retriever.search(
            query,
            top_k=self.candidate_k,
        )

        return reciprocal_rank_fusion(
            bm25_results=bm25_results,
            semantic_results=semantic_results,
            top_k=top_k,
            rank_constant=self.rank_constant,
        )
