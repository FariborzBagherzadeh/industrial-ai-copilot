import os
from uuid import uuid4

import numpy as np
import pytest

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.database.connection import get_connection
from industrial_ai_copilot.database.vector_store import PgVectorStore


class FakeEncoder:
    def encode_documents(self, texts):
        vectors = np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        )

        for index, text in enumerate(texts):
            if text == "installation":
                vectors[index, 0] = 1.0
            else:
                vectors[index, 1] = 1.0

        return vectors

    def encode_query(self, query):
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


def make_chunk(chunk_id, text):
    return DocumentChunk(
        chunk_id=chunk_id,
        document_name="test.pdf",
        page_number=1,
        chunk_index=int(chunk_id),
        text=text,
        word_start=0,
        word_end=1,
        strategy="fixed",
    )


@pytest.mark.skipif(
    os.getenv("RUN_DB_TESTS") != "1",
    reason="Requires a running PostgreSQL database",
)
def test_index_and_search():
    collection_id = f"test_{uuid4().hex}"

    store = PgVectorStore(
        collection_id=collection_id,
        embedding_model="fake-model",
    )

    encoder = FakeEncoder()

    chunks = [
        make_chunk("0", "installation"),
        make_chunk("1", "machine"),
    ]

    try:
        first = store.index_chunks(chunks, encoder)

        assert first["embedded"] == 2

        second = store.index_chunks(chunks, encoder)

        assert second["embedded"] == 0
        assert second["reused"] == 2

        results = store.search(
            encoder.encode_query("installation"),
            top_k=2,
            exact=True,
        )

        assert len(results) == 2
        assert results[0].chunk.chunk_id == "0"
        assert results[0].score == pytest.approx(1.0)

        updated = store.index_chunks(
            chunks[:1],
            encoder,
        )

        assert updated["deleted"] == 1

    finally:
        with get_connection() as connection:
            connection.execute(
                """
                DELETE FROM document_chunks
                WHERE collection_id = %s
                """,
                (collection_id,),
            )
