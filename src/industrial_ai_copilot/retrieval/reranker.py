from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from industrial_ai_copilot.retrieval.models import SearchResult

RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class RelevanceScorer(Protocol):
    """Interface for query-document relevance scoring."""

    def score(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]: ...


@dataclass
class RerankedSearchResult(SearchResult):
    """Search result with its original retrieval information."""

    original_rank: int
    original_score: float


class CrossEncoderScorer:
    """Score query-document pairs using a cross-encoder."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = 512,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        if max_length < 1:
            raise ValueError("max_length must be positive")

        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size

        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            token=False,
        )

    def score(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not passages:
            return []

        pairs = [(query, passage) for passage in passages]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        return [float(score) for score in scores]


class Reranker:
    """Reorder retrieved candidates by query relevance."""

    def __init__(
        self,
        scorer: RelevanceScorer,
    ) -> None:
        self.scorer = scorer

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[RerankedSearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not candidates:
            return []

        passages = [candidate.chunk.text for candidate in candidates]

        scores = self.scorer.score(
            query=query,
            passages=passages,
        )

        if len(scores) != len(candidates):
            raise ValueError("Number of scores must match number of candidates")

        if not all(isfinite(score) for score in scores):
            raise ValueError("Reranker returned non-finite scores")

        ranked_candidates = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: (-item[1], item[0].rank),
        )

        return [
            RerankedSearchResult(
                chunk=candidate.chunk,
                score=score,
                rank=rank,
                original_rank=candidate.rank,
                original_score=candidate.score,
            )
            for rank, (candidate, score) in enumerate(
                ranked_candidates[:top_k],
                start=1,
            )
        ]
