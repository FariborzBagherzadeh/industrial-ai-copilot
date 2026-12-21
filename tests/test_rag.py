import pytest

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.rag.context import build_context
from industrial_ai_copilot.rag.models import (
    Claim,
    GeneratedAnswer,
    GenerationResult,
    Source,
)
from industrial_ai_copilot.rag.pipeline import (
    RAGPipeline,
    validate_answer,
)
from industrial_ai_copilot.retrieval.models import SearchResult


def make_result(
    chunk_id="chunk-1",
    text="LinuxCNC controls CNC machines.",
    rank=1,
):
    return SearchResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            document_name="LinuxCNC",
            page_number=1,
            chunk_index=0,
            text=text,
            word_start=0,
            word_end=len(text.split()),
            strategy="fixed",
        ),
        score=0.9,
        rank=rank,
    )


@pytest.fixture
def sources():
    return [
        Source(
            source_id="S1",
            chunk_id="chunk-1",
            document_name="LinuxCNC",
            page_number=1,
            text="LinuxCNC controls CNC machines.",
        )
    ]


def test_context_construction():
    context = build_context(
        [make_result()],
        count_tokens=len,
    )

    assert len(context.sources) == 1
    assert context.sources[0].source_id == "S1"


def test_context_metadata_preserved():
    context = build_context(
        [make_result()],
        count_tokens=len,
    )

    assert context.sources[0].document_name == "LinuxCNC"
    assert context.sources[0].page_number == 1


def test_duplicate_chunks_removed():
    result = make_result()

    context = build_context(
        [result, result],
        count_tokens=len,
    )

    assert len(context.sources) == 1


def test_empty_chunks_ignored():
    context = build_context(
        [make_result(text="")],
        count_tokens=len,
    )

    assert context.sources == []


def test_context_budget():
    context = build_context(
        [make_result()],
        token_budget=10,
        count_tokens=len,
    )

    assert context.sources == []


def test_valid_citation(sources):
    answer = GeneratedAnswer(
        answerable=True,
        claims=[
            Claim(
                text="LinuxCNC controls CNC machines.",
                source_ids=["S1"],
            )
        ],
    )

    validate_answer(answer, sources)


def test_invalid_citation(sources):
    answer = GeneratedAnswer(
        answerable=True,
        claims=[
            Claim(
                text="Example answer",
                source_ids=["S99"],
            )
        ],
    )

    with pytest.raises(ValueError):
        validate_answer(answer, sources)


def test_missing_citations(sources):
    answer = GeneratedAnswer(
        answerable=True,
        claims=[
            Claim(
                text="Example answer",
                source_ids=[],
            )
        ],
    )

    with pytest.raises(ValueError):
        validate_answer(answer, sources)


def test_unanswerable_response(sources):
    answer = GeneratedAnswer(
        answerable=False,
        claims=[],
    )

    validate_answer(answer, sources)


def test_inconsistent_response(sources):
    answer = GeneratedAnswer(
        answerable=False,
        claims=[
            Claim(
                text="Example answer",
                source_ids=["S1"],
            )
        ],
    )

    with pytest.raises(ValueError):
        validate_answer(answer, sources)


def test_answer_without_claims(sources):
    answer = GeneratedAnswer(
        answerable=True,
        claims=[],
    )

    with pytest.raises(ValueError):
        validate_answer(answer, sources)


class FakeRetriever:
    def search(self, query, top_k):
        return []


class FakeReranker:
    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def generate(self, question, context):
        self.calls += 1

        return GenerationResult(
            answer=GeneratedAnswer(
                answerable=False,
                claims=[],
            )
        )


def test_pipeline_without_evidence():
    llm = FakeLLM()

    pipeline = RAGPipeline(
        retriever=FakeRetriever(),
        reranker=FakeReranker(),
        llm=llm,
    )

    result = pipeline.answer("What is LinuxCNC?")

    assert result.answerable is False
    assert result.sources == []
    assert llm.calls == 0
