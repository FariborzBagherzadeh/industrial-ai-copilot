from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.retrieval.models import SearchResult


class TextEncoder(Protocol):
    """Interface required by the semantic retriever."""

    def encode_documents(
        self,
        texts: list[str],
    ) -> NDArray[np.float32]: ...

    def encode_query(
        self,
        query: str,
    ) -> NDArray[np.float32]: ...


def l2_normalize(
    vectors: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Normalize vectors along their last dimension."""

    norms = np.linalg.norm(
        vectors,
        axis=-1,
        keepdims=True,
    )

    return np.divide(
        vectors,
        norms,
        out=np.zeros_like(vectors),
        where=norms > 0,
    )


class SemanticRetriever:
    """Exact cosine-similarity search engine."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        encoder: TextEncoder,
    ) -> None:
        self.chunks = list(chunks)
        self.encoder = encoder

        self.embeddings = self._build_index()

    def _build_index(self) -> NDArray[np.float32]:
        """Generate and normalize document embeddings."""

        if not self.chunks:
            return np.empty(
                (0, 0),
                dtype=np.float32,
            )

        texts = [chunk.text for chunk in self.chunks]

        vectors = np.asarray(
            self.encoder.encode_documents(texts),
            dtype=np.float32,
        )

        if vectors.ndim != 2 or vectors.shape[0] != len(self.chunks):
            raise ValueError("Invalid document embedding shape")

        if not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding values")

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Zero document embedding")

        return l2_normalize(vectors)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Retrieve the most semantically similar chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not query.strip() or not self.chunks:
            return []

        query_vector = np.asarray(
            self.encoder.encode_query(query),
            dtype=np.float32,
        )

        if query_vector.shape != (self.embeddings.shape[1],):
            raise ValueError("Invalid query embedding shape")

        if not np.isfinite(query_vector).all():
            raise ValueError("Invalid query embedding values")

        if np.linalg.norm(query_vector) == 0:
            raise ValueError("Zero query embedding")

        query_vector = l2_normalize(query_vector)

        scores = self.embeddings @ query_vector

        ranked_indices = np.argsort(
            -scores,
            kind="stable",
        )[:top_k]

        return [
            SearchResult(
                chunk=self.chunks[int(doc_index)],
                score=float(scores[doc_index]),
                rank=rank,
            )
            for rank, doc_index in enumerate(
                ranked_indices,
                start=1,
            )
        ]
