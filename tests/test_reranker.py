import pytest

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.retrieval.models import SearchResult
from industrial_ai_copilot.retrieval.reranker import Reranker


class FakeScorer:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls = 0

    def score(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        self.calls += 1
        return self.scores


def make_candidate(rank: int) -> SearchResult:
    chunk = DocumentChunk(
        chunk_id=f"chunk-{rank}",
        document_name="LinuxCNC",
        page_number=rank,
        chunk_index=0,
        text=f"Example passage {rank}",
        word_start=0,
        word_end=3,
        strategy="fixed",
    )

    return SearchResult(
        chunk=chunk,
        score=1.0 / rank,
        rank=rank,
    )


@pytest.fixture
def candidates() -> list[SearchResult]:
    return [
        make_candidate(1),
        make_candidate(2),
        make_candidate(3),
    ]


def test_reranking_order(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    results = reranker.rerank("LinuxCNC", candidates)

    assert [r.chunk.chunk_id for r in results] == [
        "chunk-2",
        "chunk-3",
        "chunk-1",
    ]


def test_top_k(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    results = reranker.rerank(
        "LinuxCNC",
        candidates,
        top_k=2,
    )

    assert len(results) == 2


def test_original_rank_preserved(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    results = reranker.rerank("LinuxCNC", candidates)

    assert results[0].rank == 1
    assert results[0].original_rank == 2


def test_original_score_preserved(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    results = reranker.rerank("LinuxCNC", candidates)

    assert results[0].score == pytest.approx(0.9)
    assert results[0].original_score == pytest.approx(0.5)


def test_metadata_preserved(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    results = reranker.rerank("LinuxCNC", candidates)

    assert results[0].chunk == candidates[1].chunk


def test_empty_candidates():
    scorer = FakeScorer([])
    reranker = Reranker(scorer)

    assert reranker.rerank("LinuxCNC", []) == []
    assert scorer.calls == 0


def test_equal_scores(candidates):
    reranker = Reranker(FakeScorer([0.5, 0.5, 0.5]))

    results = reranker.rerank("LinuxCNC", candidates)

    assert [r.original_rank for r in results] == [1, 2, 3]


def test_invalid_top_k(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    with pytest.raises(ValueError):
        reranker.rerank("LinuxCNC", candidates, top_k=0)


def test_empty_query(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    with pytest.raises(ValueError):
        reranker.rerank("   ", candidates)


def test_score_count_mismatch(candidates):
    reranker = Reranker(FakeScorer([0.2]))

    with pytest.raises(ValueError):
        reranker.rerank("LinuxCNC", candidates)


@pytest.mark.parametrize(
    "invalid_score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_score(candidates, invalid_score):
    reranker = Reranker(FakeScorer([0.2, invalid_score, 0.5]))

    with pytest.raises(ValueError):
        reranker.rerank("LinuxCNC", candidates)


def test_candidates_not_modified(candidates):
    reranker = Reranker(FakeScorer([0.2, 0.9, 0.5]))

    reranker.rerank("LinuxCNC", candidates)

    assert [result.rank for result in candidates] == [1, 2, 3]
