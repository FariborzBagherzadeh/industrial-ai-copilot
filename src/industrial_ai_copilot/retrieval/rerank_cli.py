import argparse
from pathlib import Path
from time import perf_counter

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.database.vector_store import PgVectorStore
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
    RERANKER_MODEL_NAME,
    CrossEncoderScorer,
    Reranker,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid retrieval with cross-encoder reranking"
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks_fixed_120_20.json"),
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--collection",
        type=str,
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
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--approximate",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.query.strip():
        parser.error("Query cannot be empty")

    if not 1 <= args.top_k <= args.candidate_k:
        parser.error("Require 1 <= top-k <= candidate-k")

    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    return args


def main() -> None:
    args = parse_args()

    chunks = read_chunks(args.chunks)
    collection_id = args.collection or args.chunks.stem

    store = PgVectorStore(
        collection_id=collection_id,
        embedding_model=MODEL_NAME,
    )

    local_ids = {chunk.chunk_id for chunk in chunks}
    indexed_ids = store.get_existing_ids()

    if local_ids != indexed_ids:
        raise RuntimeError(
            "Local chunks and database collection do not match. "
            "Rebuild the pgvector index before searching."
        )

    print("Loading embedding model...")

    start = perf_counter()

    encoder = EmbeddingModel(
        device=args.device,
        batch_size=args.batch_size,
    )

    embedding_load_time = perf_counter() - start

    print("Loading reranking model...")

    start = perf_counter()

    scorer = CrossEncoderScorer(
        device=args.device,
        batch_size=args.batch_size,
    )

    reranker_load_time = perf_counter() - start

    bm25 = BM25Retriever(chunks)

    semantic = PgVectorRetriever(
        store=store,
        encoder=encoder,
        exact=not args.approximate,
    )

    hybrid = HybridRetriever(
        bm25_retriever=bm25,
        semantic_retriever=semantic,
        candidate_k=args.candidate_k,
    )

    reranker = Reranker(scorer)

    start = perf_counter()

    candidates = hybrid.search(
        query=args.query,
        top_k=args.candidate_k,
    )

    retrieval_time = perf_counter() - start

    start = perf_counter()

    results = reranker.rerank(
        query=args.query,
        candidates=candidates,
        top_k=args.top_k,
    )

    reranking_time = perf_counter() - start

    print("\nHybrid retrieval results")
    print("-" * 70)

    for result in candidates[: args.top_k]:
        print(
            f"Rank {result.rank} | "
            f"{result.chunk.document_name} | "
            f"Page {result.chunk.page_number} | "
            f"RRF {result.score:.6f}"
        )

    print("\nReranked results")
    print("-" * 70)

    for result in results:
        improvement = result.original_rank - result.rank

        print(
            f"\nRank {result.rank} | "
            f"Original rank {result.original_rank} | "
            f"Change {improvement:+d}"
        )

        print(f"Reranker score: {result.score:.6f}")
        print(f"Original RRF score: {result.original_score:.6f}")
        print(f"Document: {result.chunk.document_name}")
        print(f"Page: {result.chunk.page_number}")
        print(f"Chunk ID: {result.chunk.chunk_id}")
        print(f"Text: {result.chunk.text}")

    print("\nPerformance summary")
    print("-" * 70)
    print(f"Reranker: {RERANKER_MODEL_NAME}")
    print(f"Device: {args.device}")
    print(f"Candidates: {len(candidates)}")
    print(f"Final results: {len(results)}")
    print(f"Embedding model load: {embedding_load_time:.3f}s")
    print(f"Reranker model load: {reranker_load_time:.3f}s")
    print(f"Hybrid retrieval: {retrieval_time:.3f}s")
    print(f"Reranking: {reranking_time:.3f}s")
    print(f"Total search latency: {retrieval_time + reranking_time:.3f}s")


if __name__ == "__main__":
    main()
