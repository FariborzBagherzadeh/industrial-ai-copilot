import json
from pathlib import Path


def load_chunks(file_path: Path) -> list[dict]:
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    data_dir = Path("data/processed")

    fixed = load_chunks(data_dir / "chunks_fixed_120_20.json")

    sentence = load_chunks(data_dir / "chunks_sentence_120_20.json")

    def chunk_key(chunk: dict) -> tuple:
        return (
            chunk["document_name"],
            chunk["page_number"],
            chunk["word_start"],
            chunk["word_end"],
            chunk["text"],
        )

    fixed_keys = {chunk_key(chunk) for chunk in fixed}
    sentence_keys = {chunk_key(chunk) for chunk in sentence}

    identical = fixed_keys & sentence_keys
    fixed_only = fixed_keys - sentence_keys
    sentence_only = sentence_keys - fixed_keys

    print(f"Identical chunks: {len(identical)}")
    print(f"Unique to fixed: {len(fixed_only)}")
    print(f"Unique to sentence: {len(sentence_only)}")

    if fixed_only:
        print("\nExample fixed-only chunk:")
        print(sorted(fixed_only)[0][-1])

    if sentence_only:
        print("\nExample sentence-only chunk:")
        print(sorted(sentence_only)[0][-1])


if __name__ == "__main__":
    main()
