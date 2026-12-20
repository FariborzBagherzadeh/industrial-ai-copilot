import argparse
import logging
from pathlib import Path
from time import perf_counter

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.database.vector_store import PgVectorStore
from industrial_ai_copilot.retrieval.embeddings import (
    MODEL_NAME,
    EmbeddingModel,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Industrial AI Copilot pgvector retrieval"
    )

    parser.add_argument(
        "action",
        choices=["index", "search"],
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks_fixed_120_20.json"),
    )

    parser.add_argument("--collection", default=None)
    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--document", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--rebuild", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    collection_id = args.collection or args.chunks.stem

    store = PgVectorStore(
        collection_id=collection_id,
        embedding_model=MODEL_NAME,
    )

    if args.action == "index":
        chunks = read_chunks(args.chunks)

        print("Loading embedding model...")

        encoder = EmbeddingModel(device=args.device)

        start = perf_counter()

        statistics = store.index_chunks(
            chunks=chunks,
            encoder=encoder,
            rebuild=args.rebuild,
        )

        elapsed = perf_counter() - start

        print("\nIndexing summary")
        print("-" * 40)
        print(f"Collection: {collection_id}")
        print(f"Total chunks: {statistics['total']}")
        print(f"New embeddings: {statistics['embedded']}")
        print(f"Reused embeddings: {statistics['reused']}")
        print(f"Deleted chunks: {statistics['deleted']}")
        print(f"Indexing time: {elapsed:.2f} seconds")

        return

    if not store.get_existing_ids():
        raise SystemExit("Collection is empty. Run the index command first.")

    encoder = EmbeddingModel(device=args.device)

    def run_query(query: str) -> None:
        if not query.strip():
            return

        start = perf_counter()

        query_vector = encoder.encode_query(query)

        embedding_ms = (perf_counter() - start) * 1000

        start = perf_counter()

        results = store.search(
            query_vector=query_vector,
            top_k=args.top_k,
            document_name=args.document,
            exact=args.exact,
        )

        database_ms = (perf_counter() - start) * 1000

        print(f"\nQuery: {query}")
        print(f"Query embedding: {embedding_ms:.2f} ms")
        print(f"Database retrieval: {database_ms:.2f} ms")
        print(f"Total retrieval: {embedding_ms + database_ms:.2f} ms")

        for result in results:
            chunk = result.chunk

            print("\n" + "=" * 60)
            print(f"Rank: {result.rank}")
            print(f"Similarity: {result.score:.4f}")
            print(f"Document: {chunk.document_name}")
            print(f"Page: {chunk.page_number}")
            print("-" * 60)
            print(chunk.text)

    if args.query is not None:
        run_query(args.query)
        return

    print("\nInteractive search. Type 'exit' to quit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.casefold() == "exit":
            break

        run_query(query)


if __name__ == "__main__":
    main()
