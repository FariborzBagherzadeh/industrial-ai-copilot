import pytest

from industrial_ai_copilot.chunking.splitter import chunk_page
from industrial_ai_copilot.ingestion.models import DocumentPage


@pytest.fixture
def sample_page() -> DocumentPage:
    return DocumentPage(
        document_name="manual.pdf",
        page_number=5,
        text="one two three four five six seven eight",
    )


def test_fixed_chunking(sample_page):
    chunks = chunk_page(
        sample_page,
        chunk_size=5,
        overlap=2,
    )

    assert len(chunks) == 2

    assert chunks[0].text == "one two three four five"
    assert chunks[1].text == "four five six seven eight"


def test_metadata_preserved(sample_page):
    chunks = chunk_page(sample_page)

    assert chunks[0].document_name == "manual.pdf"
    assert chunks[0].page_number == 5


def test_chunk_ids_are_deterministic(sample_page):
    first = chunk_page(sample_page)
    second = chunk_page(sample_page)

    assert first[0].chunk_id == second[0].chunk_id


def test_invalid_overlap(sample_page):
    with pytest.raises(ValueError):
        chunk_page(
            sample_page,
            chunk_size=5,
            overlap=5,
        )


def test_empty_page():
    page = DocumentPage(
        document_name="empty.pdf",
        page_number=1,
        text="",
    )

    assert chunk_page(page) == []


def test_sentence_boundary():
    page = DocumentPage(
        document_name="manual.pdf",
        page_number=1,
        text="One two three. Four five six. Seven eight nine ten.",
    )

    chunks = chunk_page(
        page,
        chunk_size=8,
        overlap=2,
        strategy="sentence",
    )

    assert chunks[0].text == "One two three. Four five six."

    assert all(len(chunk.text.split()) <= 8 for chunk in chunks)

    assert chunks[-1].word_end == 10


def test_all_words_covered(sample_page):
    chunks = chunk_page(
        sample_page,
        chunk_size=4,
        overlap=1,
    )

    covered = {
        index
        for chunk in chunks
        for index in range(
            chunk.word_start,
            chunk.word_end,
        )
    }

    assert covered == set(range(8))
