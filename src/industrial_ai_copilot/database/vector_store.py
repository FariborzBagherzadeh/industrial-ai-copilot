import numpy as np
from pgvector import Vector

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.database.connection import get_connection
from industrial_ai_copilot.retrieval.models import SearchResult
from industrial_ai_copilot.retrieval.semantic import (
    TextEncoder,
    l2_normalize,
)


class PgVectorStore:
    """Persistent vector storage and retrieval."""

    def __init__(
        self,
        collection_id: str,
        embedding_model: str,
    ) -> None:
        self.collection_id = collection_id
        self.embedding_model = embedding_model

    def get_existing_ids(self) -> set[str]:
        """Get already indexed chunks for this model."""

        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT chunk_id
                FROM document_chunks
                WHERE collection_id = %s
                  AND embedding_model = %s
                """,
                (
                    self.collection_id,
                    self.embedding_model,
                ),
            ).fetchall()

        return {row["chunk_id"] for row in rows}

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        encoder: TextEncoder,
        rebuild: bool = False,
    ) -> dict[str, int]:
        """Synchronize a collection with its current chunks."""

        if not chunks:
            raise ValueError("Cannot index an empty collection")

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Duplicate chunk IDs")

        existing_ids = set() if rebuild else self.get_existing_ids()

        new_chunks = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]

        rows = []

        if new_chunks:
            embeddings = np.asarray(
                encoder.encode_documents([chunk.text for chunk in new_chunks]),
                dtype=np.float32,
            )

            expected_shape = (len(new_chunks), 384)

            if embeddings.shape != expected_shape:
                raise ValueError(
                    f"Expected {expected_shape}, received {embeddings.shape}"
                )

            if not np.isfinite(embeddings).all():
                raise ValueError("Invalid embedding values")

            if np.any(np.linalg.norm(embeddings, axis=1) == 0):
                raise ValueError("Zero document embedding")

            embeddings = l2_normalize(embeddings)

            for chunk, embedding in zip(
                new_chunks,
                embeddings,
                strict=True,
            ):
                rows.append(
                    (
                        self.collection_id,
                        chunk.chunk_id,
                        chunk.document_name,
                        chunk.page_number,
                        chunk.chunk_index,
                        chunk.text,
                        chunk.word_start,
                        chunk.word_end,
                        chunk.strategy,
                        self.embedding_model,
                        Vector(embedding),
                    )
                )

        with get_connection() as connection:
            deleted = connection.execute(
                """
                DELETE FROM document_chunks
                WHERE collection_id = %s
                  AND (
                      embedding_model <> %s
                      OR NOT (
                          chunk_id = ANY(%s::text[])
                      )
                  )
                """,
                (
                    self.collection_id,
                    self.embedding_model,
                    chunk_ids,
                ),
            ).rowcount

            if rows:
                with connection.cursor() as cursor:
                    cursor.executemany(
                        """
                        INSERT INTO document_chunks (
                            collection_id,
                            chunk_id,
                            document_name,
                            page_number,
                            chunk_index,
                            text,
                            word_start,
                            word_end,
                            strategy,
                            embedding_model,
                            embedding
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (
                            collection_id,
                            chunk_id
                        )
                        DO UPDATE SET
                            document_name =
                                EXCLUDED.document_name,
                            page_number =
                                EXCLUDED.page_number,
                            chunk_index =
                                EXCLUDED.chunk_index,
                            text = EXCLUDED.text,
                            word_start =
                                EXCLUDED.word_start,
                            word_end =
                                EXCLUDED.word_end,
                            strategy = EXCLUDED.strategy,
                            embedding_model =
                                EXCLUDED.embedding_model,
                            embedding =
                                EXCLUDED.embedding
                        """,
                        rows,
                    )

        return {
            "total": len(chunks),
            "embedded": len(new_chunks),
            "reused": len(chunks) - len(new_chunks),
            "deleted": deleted,
        }

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        document_name: str | None = None,
        exact: bool = False,
    ) -> list[SearchResult]:
        """Search stored vectors with cosine distance."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        vector = np.asarray(
            query_vector,
            dtype=np.float32,
        )

        if vector.shape != (384,):
            raise ValueError("Expected a 384-dimensional vector")

        if not np.isfinite(vector).all():
            raise ValueError("Invalid query embedding values")

        if np.linalg.norm(vector) == 0:
            raise ValueError("Zero query embedding")

        vector = Vector(l2_normalize(vector))

        with get_connection() as connection:
            if exact:
                connection.execute("SET LOCAL enable_indexscan = off")

            rows = connection.execute(
                """
                SELECT
                    chunk_id,
                    document_name,
                    page_number,
                    chunk_index,
                    text,
                    word_start,
                    word_end,
                    strategy,
                    1 - (
                        embedding <=> %(embedding)s
                    ) AS score

                FROM document_chunks

                WHERE collection_id = %(collection)s
                  AND embedding_model = %(model)s
                  AND (
                      %(document)s::text IS NULL
                      OR document_name = %(document)s
                  )

                ORDER BY embedding <=> %(embedding)s
                LIMIT %(top_k)s
                """,
                {
                    "embedding": vector,
                    "collection": self.collection_id,
                    "model": self.embedding_model,
                    "document": document_name,
                    "top_k": top_k,
                },
            ).fetchall()

        results = []

        for rank, row in enumerate(rows, start=1):
            score = float(row.pop("score"))

            results.append(
                SearchResult(
                    chunk=DocumentChunk(**row),
                    score=score,
                    rank=rank,
                )
            )

        return results
