import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from industrial_ai_copilot.chunking.splitter import chunk_documents
from industrial_ai_copilot.ingestion.storage import read_documents


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Industrial AI Copilot chunking pipeline"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/documents.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--strategy",
        choices=["fixed", "sentence"],
        default="fixed",
    )

    args = parser.parse_args()

    documents = read_documents(args.input)

    chunks = chunk_documents(
        documents=documents,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        strategy=args.strategy,
    )

    output_path = args.output or Path(
        f"data/processed/chunks_{args.strategy}_{args.chunk_size}_{args.overlap}.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            [asdict(chunk) for chunk in chunks],
            file,
            ensure_ascii=False,
            indent=2,
        )

    word_counts = [len(chunk.text.split()) for chunk in chunks]

    original_words = sum(len(page.text.split()) for page in documents)

    indexed_words = sum(word_counts)

    print("\nChunking summary")
    print("-" * 40)
    print(f"Strategy: {args.strategy}")
    print(f"Chunk size: {args.chunk_size}")
    print(f"Overlap: {args.overlap}")
    print(f"Document pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Original words: {original_words}")
    print(f"Indexed words: {indexed_words}")

    if word_counts:
        print(f"Average chunk size: {mean(word_counts):.1f}")
        print(f"Smallest chunk: {min(word_counts)}")
        print(f"Largest chunk: {max(word_counts)}")

    if original_words:
        print(f"Index expansion: {indexed_words / original_words:.2f}x")

    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
