import argparse
import logging
from pathlib import Path

from industrial_ai_copilot.ingestion.batch_loader import load_documents
from industrial_ai_copilot.ingestion.storage import save_documents


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Industrial AI Copilot document ingestion"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing PDF documents",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/documents.json"),
        help="Output JSON file",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    documents = load_documents(args.input)

    if not documents:
        raise SystemExit("No document pages were extracted.")

    save_documents(documents, args.output)

    total_characters = sum(len(page.text) for page in documents)
    empty_pages = sum(not page.text.strip() for page in documents)
    total_documents = len({page.document_name for page in documents})

    print("\nIngestion summary")
    print("-" * 40)
    print(f"Documents: {total_documents}")
    print(f"Pages: {len(documents)}")
    print(f"Empty pages: {empty_pages}")
    print(f"Total characters: {total_characters}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
