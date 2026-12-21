from collections.abc import Sequence
from dataclasses import dataclass
from math import log2

PageKey = tuple[str, int]


@dataclass(frozen=True)
class RetrievalMetrics:
    precision: float
    recall: float
    hit_rate: float
    reciprocal_rank: float
    ndcg: float


def calculate_metrics(
    retrieved_pages: Sequence[PageKey],
    relevant_pages: set[PageKey],
    k: int = 5,
) -> RetrievalMetrics:
    """Evaluate chunk rankings using page-level relevance."""

    if k < 1:
        raise ValueError("k must be positive")

    if not relevant_pages:
        raise ValueError("relevant_pages cannot be empty")

    seen_pages: set[PageKey] = set()
    relevance = []

    for page in retrieved_pages[:k]:
        is_relevant = page in relevant_pages and page not in seen_pages

        relevance.append(int(is_relevant))
        seen_pages.add(page)

    relevant_count = sum(relevance)

    precision = relevant_count / k

    recall = relevant_count / len(relevant_pages)

    hit_rate = float(relevant_count > 0)

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, is_relevant in enumerate(
                relevance,
                start=1,
            )
            if is_relevant
        ),
        0.0,
    )

    dcg = sum(
        is_relevant / log2(rank + 1)
        for rank, is_relevant in enumerate(
            relevance,
            start=1,
        )
    )

    ideal_count = min(k, len(relevant_pages))

    ideal_dcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_count + 1))

    ndcg = dcg / ideal_dcg

    return RetrievalMetrics(
        precision=precision,
        recall=recall,
        hit_rate=hit_rate,
        reciprocal_rank=reciprocal_rank,
        ndcg=ndcg,
    )
