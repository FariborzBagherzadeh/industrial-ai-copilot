import argparse
from pathlib import Path
from time import perf_counter

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.database.vector_store import PgVectorStore
from industrial_ai_copilot.rag.llm import OpenAIProvider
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial AI Copilot")

    parser.add_argument(
        "--query",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks_fixed_120_20.json"),
    )

    parser.add_argument(
        "--collection",
        default=None,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--token-budget",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    if not args.query.strip():
        parser.error("Query cannot be empty")

    if not 1 <= args.top_k <= args.candidate_k:
        parser.error("Require 1 <= top-k <= candidate-k")

    if args.token_budget < 1:
        parser.error("token-budget must be positive")

    llm = OpenAIProvider()

    chunks = read_chunks(args.chunks)

    collection_id = args.collection or args.chunks.stem

    store = PgVectorStore(
        collection_id=collection_id,
        embedding_model=MODEL_NAME,
    )

    local_ids = {chunk.chunk_id for chunk in chunks}

    if local_ids != store.get_existing_ids():
        raise RuntimeError("Local chunks and database collection do not match")

    print("Loading embedding model...")

    encoder = EmbeddingModel(
        device=args.device,
        batch_size=8,
    )

    bm25 = BM25Retriever(chunks)

    semantic = PgVectorRetriever(
        store=store,
        encoder=encoder,
        exact=True,
    )

    hybrid = HybridRetriever(
        bm25_retriever=bm25,
        semantic_retriever=semantic,
        candidate_k=args.candidate_k,
    )

    print("Loading reranking model...")

    reranker = Reranker(
        CrossEncoderScorer(
            device=args.device,
            batch_size=8,
        )
    )

    pipeline = RAGPipeline(
        retriever=hybrid,
        reranker=reranker,
        llm=llm,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
        token_budget=args.token_budget,
    )

    print("\nQuestion")
    print("-" * 60)
    print(args.query)

    start = perf_counter()

    result = pipeline.answer(args.query)

    elapsed = perf_counter() - start

    print("\nAnswer")
    print("-" * 60)

    if result.answerable:
        for claim in result.claims:
            citations = ", ".join(claim.source_ids)

            print(f"{claim.text} [{citations}]")

    else:
        print(
            "Insufficient information in the retrieved "
            "documentation to answer this question."
        )

    if result.sources:
        print("\nSources")
        print("-" * 60)

        for source in result.sources:
            print(
                f"[{source.source_id}] "
                f"{source.document_name}, "
                f"page {source.page_number}"
            )

    print("\nPerformance summary")
    print("-" * 60)
    print(f"LLM: {llm.model_name}")
    print(f"Answerable: {result.answerable}")
    print(f"Context tokens (estimated): {result.context_tokens}")
    print(f"API input tokens: {result.input_tokens}")
    print(f"API output tokens: {result.output_tokens}")
    print(f"Cited sources: {len(result.sources)}")
    print(f"Total response latency: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
