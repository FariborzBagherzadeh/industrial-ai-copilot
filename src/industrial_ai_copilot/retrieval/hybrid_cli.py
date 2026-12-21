import argparse
import logging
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


def run_query(
    retriever: HybridRetriever,
    query: str,
    top_k: int,
) -> None:
    start = perf_counter()

    results = retriever.search(query, top_k=top_k)

    elapsed_ms = (perf_counter() - start) * 1000

    print(f"\nQuery: {query}")
    print(f"Retrieval time: {elapsed_ms:.2f} ms")
    print(f"Results: {len(results)}")

    for result in results:
        chunk = result.chunk

        print("\n" + "=" * 60)

        print(f"Hybrid rank: {result.rank}")
        print(f"RRF score: {result.score:.6f}")

        print(f"BM25 rank: {result.bm25_rank}")
        print(f"BM25 score: {result.bm25_score}")

        print(f"Semantic rank: {result.semantic_rank}")
        print(f"Semantic score: {result.semantic_score}")

        print(f"Document: {chunk.document_name}")
        print(f"Page: {chunk.page_number}")
        print("-" * 60)
        print(chunk.text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Industrial AI Copilot hybrid retrieval"
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks_fixed_120_20.json"),
    )
    parser.add_argument("--collection", default=None)
    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rank-constant", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--approximate",
        action="store_true",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    chunks = read_chunks(args.chunks)

    collection_id = args.collection or args.chunks.stem

    store = PgVectorStore(
        collection_id=collection_id,
        embedding_model=MODEL_NAME,
    )

    local_ids = {chunk.chunk_id for chunk in chunks}

    database_ids = store.get_existing_ids()

    if not local_ids:
        raise SystemExit("Local chunk collection is empty.")

    if local_ids != database_ids:
        raise SystemExit(
            "The local chunks and PostgreSQL collection "
            "do not match. Index the collection first."
        )

    print("Initializing BM25 retriever...")

    bm25 = BM25Retriever(chunks)

    print("Loading embedding model...")

    encoder = EmbeddingModel(
        device=args.device,
    )

    semantic = PgVectorRetriever(
        store=store,
        encoder=encoder,
        exact=not args.approximate,
    )

    hybrid = HybridRetriever(
        bm25_retriever=bm25,
        semantic_retriever=semantic,
        candidate_k=args.candidate_k,
        rank_constant=args.rank_constant,
    )

    print("\nHybrid retriever initialized")
    print("-" * 40)
    print(f"Collection: {collection_id}")
    print(f"Chunks: {len(chunks)}")
    print(f"Candidate K: {args.candidate_k}")
    print(f"Final K: {args.top_k}")
    print(f"RRF constant: {args.rank_constant}")
    print(f"Exact vector search: {not args.approximate}")

    if args.query is not None:
        run_query(
            hybrid,
            args.query,
            args.top_k,
        )
        return

    print("\nInteractive search. Type 'exit' to quit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.casefold() == "exit":
            break

        if not query:
            continue

        run_query(
            hybrid,
            query,
            args.top_k,
        )


if __name__ == "__main__":
    main()
