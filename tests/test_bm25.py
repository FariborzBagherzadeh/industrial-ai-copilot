import math

import pytest

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.retrieval.bm25 import BM25Retriever
from industrial_ai_copilot.retrieval.tokenizer import tokenize


def make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_name="manual.pdf",
        page_number=1,
        chunk_index=int(chunk_id),
        text=text,
        word_start=0,
        word_end=len(text.split()),
        strategy="fixed",
    )


@pytest.fixture
def retriever() -> BM25Retriever:
    chunks = [
        make_chunk("0", "G90 absolute positioning"),
        make_chunk("1", "G91 incremental positioning"),
        make_chunk("2", "LinuxCNC installation guide"),
    ]

    return BM25Retriever(chunks)


def test_tokenizer():
    assert tokenize("LinuxCNC G90 ERROR-123") == [
        "linuxcnc",
        "g90",
        "error-123",
    ]


def test_german_tokenization():
    assert tokenize("Überprüfung Straße") == [
        "überprüfung",
        "strasse",
    ]


def test_inverted_index(retriever):
    assert retriever.inverted_index["g90"] == {0: 1}
    assert retriever.inverted_index["positioning"] == {
        0: 1,
        1: 1,
    }


def test_exact_keyword_match(retriever):
    results = retriever.search("G90")

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "0"


def test_relevance_ranking(retriever):
    results = retriever.search("G90 positioning")

    assert results[0].chunk.chunk_id == "0"
    assert results[0].rank == 1


def test_top_k(retriever):
    results = retriever.search("positioning", top_k=1)

    assert len(results) == 1


def test_unknown_term(retriever):
    assert retriever.search("xyznonexistent123") == []


def test_empty_query(retriever):
    assert retriever.search("") == []


def test_empty_collection():
    retriever = BM25Retriever([])

    assert retriever.search("LinuxCNC") == []


def test_score_calculation():
    retriever = BM25Retriever(
        [
            make_chunk("0", "G90 absolute"),
            make_chunk("1", "G91 incremental"),
        ]
    )

    results = retriever.search("G90")

    expected_score = math.log(2)

    assert results[0].score == pytest.approx(expected_score)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        BM25Retriever([], k1=-1)

    with pytest.raises(ValueError):
        BM25Retriever([], b=2)


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.search("G90", top_k=0)
