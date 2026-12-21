import math
from collections import Counter, defaultdict

from industrial_ai_copilot.chunking.models import DocumentChunk
from industrial_ai_copilot.retrieval.models import SearchResult
from industrial_ai_copilot.retrieval.tokenizer import tokenize


class BM25Retriever:
    """In-memory BM25 search engine."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero")

        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")

        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b

        self.document_count = len(self.chunks)
        self.document_lengths: list[int] = []

        self.inverted_index: dict[str, dict[int, int]] = defaultdict(dict)

        self.average_document_length = 0.0
        self.idf: dict[str, float] = {}

        self._build_index()

    def _build_index(self) -> None:
        """Build term postings and calculate corpus statistics."""

        for doc_index, chunk in enumerate(self.chunks):
            tokens = tokenize(chunk.text)

            self.document_lengths.append(len(tokens))

            term_frequencies = Counter(tokens)

            for term, frequency in term_frequencies.items():
                self.inverted_index[term][doc_index] = frequency

        if self.document_count:
            self.average_document_length = (
                sum(self.document_lengths) / self.document_count
            )

        for term, postings in self.inverted_index.items():
            document_frequency = len(postings)

            self.idf[term] = math.log1p(
                (self.document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Return the highest-ranked matching chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_tokens = sorted(set(tokenize(query)))

        if not query_tokens or not self.average_document_length:
            return []

        scores: dict[int, float] = defaultdict(float)

        for term in query_tokens:
            postings = self.inverted_index.get(term)

            if not postings:
                continue

            idf = self.idf[term]

            for doc_index, term_frequency in postings.items():
                document_length = self.document_lengths[doc_index]

                numerator = term_frequency * (self.k1 + 1)

                denominator = term_frequency + self.k1 * (
                    1
                    - self.b
                    + self.b * (document_length / self.average_document_length)
                )

                scores[doc_index] += idf * numerator / denominator

        ranked_documents = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_k]

        return [
            SearchResult(
                chunk=self.chunks[doc_index],
                score=score,
                rank=rank,
            )
            for rank, (doc_index, score) in enumerate(
                ranked_documents,
                start=1,
            )
        ]
