import argparse
import logging
from pathlib import Path
from time import perf_counter

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.retrieval.embeddings import EmbeddingModel
from industrial_ai_copilot.retrieval.semantic import SemanticRetriever


def run_search(
    retriever: SemanticRetriever,
    query: str,
    top_k: int,
) -> None:
    start_time = perf_counter()

    results = retriever.search(query, top_k=top_k)

    elapsed_ms = (perf_counter() - start_time) * 1000

    print(f"\nQuery: {query}")
    print(f"Search time: {elapsed_ms:.2f} ms")
    print(f"Results: {len(results)}")

    for result in results:
        chunk = result.chunk

        print("\n" + "=" * 60)
        print(f"Rank: {result.rank}")
        print(f"Cosine similarity: {result.score:.4f}")
        print(f"Document: {chunk.document_name}")
        print(f"Page: {chunk.page_number}")
        print(f"Chunk index: {chunk.chunk_index}")
        print("-" * 60)
        print(chunk.text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Industrial AI Copilot semantic search"
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks_fixed_120_20.json"),
    )
    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    chunks = read_chunks(args.chunks)

    print("\nLoading embedding model...")

    start_time = perf_counter()

    encoder = EmbeddingModel(
        device=args.device,
        batch_size=args.batch_size,
    )

    model_time = perf_counter() - start_time

    print("\nGenerating document embeddings...")

    start_time = perf_counter()

    retriever = SemanticRetriever(
        chunks=chunks,
        encoder=encoder,
    )

    index_time = perf_counter() - start_time

    print("\nSemantic index initialized")
    print("-" * 40)
    print(f"Model: {encoder.model_name}")
    print(f"Device: {args.device}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embedding dimension: {encoder.dimension}")
    print(f"Embedding shape: {retriever.embeddings.shape}")
    print(f"Model loading time: {model_time:.2f} seconds")
    print(f"Index build time: {index_time:.2f} seconds")
    print(f"Vector storage: {retriever.embeddings.nbytes / 1024:.2f} KiB")

    if args.query is not None:
        run_search(
            retriever,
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

        run_search(
            retriever,
            query,
            args.top_k,
        )


if __name__ == "__main__":
    main()
