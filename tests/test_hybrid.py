import pytest

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.retrieval.hybrid import (
    HybridRetriever,
    reciprocal_rank_fusion,
)
from industrial_ai_copilot.retrieval.models import SearchResult


def make_result(
    chunk_id: str,
    rank: int,
    score: float = 1.0,
) -> SearchResult:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_name="manual.pdf",
        page_number=1,
        chunk_index=0,
        text=f"Content of chunk {chunk_id}",
        word_start=0,
        word_end=4,
        strategy="fixed",
    )

    return SearchResult(
        chunk=chunk,
        score=score,
        rank=rank,
    )


@pytest.fixture
def bm25_results():
    return [
        make_result("A", 1, 15.2),
        make_result("B", 2, 8.4),
        make_result("D", 3, 5.1),
    ]


@pytest.fixture
def semantic_results():
    return [
        make_result("C", 1, 0.94),
        make_result("B", 2, 0.91),
        make_result("D", 3, 0.86),
    ]


def test_rrf_ranking(
    bm25_results,
    semantic_results,
):
    results = reciprocal_rank_fusion(
        bm25_results,
        semantic_results,
    )

    assert [result.chunk.chunk_id for result in results] == ["B", "D", "A", "C"]


def test_rrf_score(
    bm25_results,
    semantic_results,
):
    results = reciprocal_rank_fusion(
        bm25_results,
        semantic_results,
        rank_constant=60,
    )

    assert results[0].score == pytest.approx(1 / 62 + 1 / 62)


def test_deduplication(
    bm25_results,
    semantic_results,
):
    results = reciprocal_rank_fusion(
        bm25_results,
        semantic_results,
    )

    assert len(results) == 4


def test_original_scores_preserved(
    bm25_results,
    semantic_results,
):
    result = reciprocal_rank_fusion(
        bm25_results,
        semantic_results,
    )[0]

    assert result.bm25_rank == 2
    assert result.semantic_rank == 2

    assert result.bm25_score == 8.4
    assert result.semantic_score == 0.91


def test_one_empty_retriever(semantic_results):
    results = reciprocal_rank_fusion(
        [],
        semantic_results,
    )

    assert [result.chunk.chunk_id for result in results] == ["C", "B", "D"]


def test_both_empty():
    assert reciprocal_rank_fusion([], []) == []


def test_duplicate_in_same_list():
    results = reciprocal_rank_fusion(
        [
            make_result("A", 1),
            make_result("A", 2),
        ],
        [],
    )

    assert len(results) == 1
    assert results[0].score == pytest.approx(1 / 61)


def test_top_k(
    bm25_results,
    semantic_results,
):
    results = reciprocal_rank_fusion(
        bm25_results,
        semantic_results,
        top_k=2,
    )

    assert len(results) == 2


def test_invalid_parameters():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [],
            [],
            rank_constant=0,
        )

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [],
            [],
            top_k=0,
        )


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.requested_k = None

    def search(self, query, top_k=5):
        self.requested_k = top_k
        return self.results[:top_k]


def test_hybrid_retriever(
    bm25_results,
    semantic_results,
):
    lexical = FakeRetriever(bm25_results)
    semantic = FakeRetriever(semantic_results)

    retriever = HybridRetriever(
        bm25_retriever=lexical,
        semantic_retriever=semantic,
        candidate_k=20,
    )

    results = retriever.search(
        "installation",
        top_k=2,
    )

    assert lexical.requested_k == 20
    assert semantic.requested_k == 20

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "B"


def test_empty_query():
    retriever = HybridRetriever(
        bm25_retriever=FakeRetriever([]),
        semantic_retriever=FakeRetriever([]),
    )

    assert retriever.search("") == []
