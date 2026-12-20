import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import BoundedSemaphore
from typing import Protocol

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.database.connection import get_connection
from industrial_ai_copilot.database.vector_store import PgVectorStore
from industrial_ai_copilot.observability.instrumentation import (
    InstrumentedPipeline,
    TimedLLM,
    TimedReranker,
    TimedRetriever,
)
from industrial_ai_copilot.rag.llm import OpenAIProvider
from industrial_ai_copilot.rag.models import RAGAnswer
from industrial_ai_copilot.rag.pipeline import RAGPipeline
from industrial_ai_copilot.retrieval.bm25 import BM25Retriever
from industrial_ai_copilot.retrieval.embeddings import (
    MODEL_NAME,
    EmbeddingModel,
)
from industrial_ai_copilot.retrieval.hybrid import HybridRetriever
from industrial_ai_copilot.retrieval.pgvector_retriever import (
    PgVectorRetriever,
)
from industrial_ai_copilot.retrieval.reranker import (
    CrossEncoderScorer,
    Reranker,
)


class AnswerService(Protocol):
    def answer(self, question: str) -> RAGAnswer: ...


@dataclass
class ServiceRuntime:
    pipeline: AnswerService
    check_ready: Callable[[], None]
    inference_slot: BoundedSemaphore = field(default_factory=BoundedSemaphore)


def check_database() -> None:
    with get_connection() as connection:
        connection.execute("SELECT 1")


@contextmanager
def build_runtime() -> Iterator[ServiceRuntime]:
    chunk_path = Path(
        os.getenv(
            "RAG_CHUNKS",
            "data/processed/chunks_fixed_120_20.json",
        )
    )

    collection_id = os.getenv(
        "RAG_COLLECTION",
        chunk_path.stem,
    )

    device = os.getenv(
        "RAG_DEVICE",
        "cpu",
    )

    chunks = read_chunks(chunk_path)

    if not chunks:
        raise RuntimeError("Chunk collection is empty")

    store = PgVectorStore(
        collection_id=collection_id,
        embedding_model=MODEL_NAME,
    )

    local_ids = {chunk.chunk_id for chunk in chunks}

    if local_ids != store.get_existing_ids():
        raise RuntimeError("Local chunks and database collection do not match")

    llm = OpenAIProvider()

    try:
        encoder = EmbeddingModel(
            device=device,
            batch_size=8,
        )

        semantic = PgVectorRetriever(
            store=store,
            encoder=encoder,
            exact=True,
        )

        hybrid = HybridRetriever(
            bm25_retriever=BM25Retriever(chunks),
            semantic_retriever=semantic,
            candidate_k=20,
        )

        reranker = Reranker(
            CrossEncoderScorer(
                device=device,
                batch_size=8,
            )
        )

        pipeline = RAGPipeline(
            retriever=TimedRetriever(hybrid),
            reranker=TimedReranker(reranker),
            llm=TimedLLM(llm),
            candidate_k=20,
            top_k=5,
            token_budget=2000,
        )

        yield ServiceRuntime(
            pipeline=InstrumentedPipeline(pipeline),
            check_ready=check_database,
            inference_slot=BoundedSemaphore(1),
        )

    finally:
        llm.client.close()
