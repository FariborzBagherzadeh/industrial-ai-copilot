from industrial_ai_copilot.database.vector_store import PgVectorStore
from industrial_ai_copilot.retrieval.models import SearchResult
from industrial_ai_copilot.retrieval.semantic import TextEncoder


class PgVectorRetriever:
    """Text-based retrieval interface for pgvector."""

    def __init__(
        self,
        store: PgVectorStore,
        encoder: TextEncoder,
        exact: bool = True,
    ) -> None:
        self.store = store
        self.encoder = encoder
        self.exact = exact

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Encode a query and retrieve relevant chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        query_vector = self.encoder.encode_query(query)

        return self.store.search(
            query_vector=query_vector,
            top_k=top_k,
            exact=self.exact,
        )
