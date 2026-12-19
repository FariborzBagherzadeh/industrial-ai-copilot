import argparse
from pathlib import Path
from time import perf_counter

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.retrieval.bm25 import BM25Retriever


def run_search(
    retriever: BM25Retriever,
    query: str,
    top_k: int,
) -> None:
    start_time = perf_counter()

    results = retriever.search(query, top_k=top_k)

    elapsed_ms = (perf_counter() - start_time) * 1000

    print(f"\nQuery: {query}")
    print(f"Search time: {elapsed_ms:.2f} ms")
    print(f"Results: {len(results)}")

    if not results:
        print("No matching passages found.")
        return

    for result in results:
        chunk = result.chunk

        print("\n" + "=" * 60)
        print(f"Rank: {result.rank}")
        print(f"Score: {result.score:.4f}")
        print(f"Document: {chunk.document_name}")
        print(f"Page: {chunk.page_number}")
        print(f"Chunk index: {chunk.chunk_index}")
        print("-" * 60)
        print(chunk.text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial AI Copilot BM25 search")

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks_fixed_120_20.json"),
    )
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)

    args = parser.parse_args()

    chunks = read_chunks(args.chunks)

    start_time = perf_counter()

    retriever = BM25Retriever(
        chunks=chunks,
        k1=args.k1,
        b=args.b,
    )

    build_time_ms = (perf_counter() - start_time) * 1000

    print("\nBM25 index initialized")
    print("-" * 40)
    print(f"Chunks: {retriever.document_count}")
    print(f"Vocabulary: {len(retriever.inverted_index)}")
    print(f"Average token count: {retriever.average_document_length:.2f}")
    print(f"Index build time: {build_time_ms:.2f} ms")
    print(f"k1: {retriever.k1}")
    print(f"b: {retriever.b}")

    if args.query is not None:
        run_search(retriever, args.query, args.top_k)
        return

    print("\nInteractive search. Type 'exit' to quit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.casefold() == "exit":
            break

        if not query:
            continue

        run_search(retriever, query, args.top_k)


if __name__ == "__main__":
    main()
