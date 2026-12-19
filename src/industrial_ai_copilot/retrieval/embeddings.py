import logging

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

MODEL_NAME = "intfloat/multilingual-e5-small"


class EmbeddingModel:
    """Multilingual E5 embedding service."""

    def __init__(
        self,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self.model_name = MODEL_NAME
        self.batch_size = batch_size

        self.model = SentenceTransformer(
            self.model_name,
            device=device,
            token=False,
        )

        self.dimension = self.model.get_sentence_embedding_dimension()
        self.max_seq_length = self.model.max_seq_length

    def _encode(
        self,
        texts: list[str],
        show_progress: bool = False,
    ) -> NDArray[np.float32]:
        """Encode a batch of texts."""

        tokenized = self.model.tokenizer(
            texts,
            padding=False,
            truncation=False,
        )

        over_limit = sum(
            len(ids) > self.max_seq_length for ids in tokenized["input_ids"]
        )

        if over_limit:
            logger.warning(
                "%d inputs exceed the model's %d-token limit and will be truncated.",
                over_limit,
                self.max_seq_length,
            )

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=show_progress,
        )

        return np.asarray(
            embeddings,
            dtype=np.float32,
        )

    def encode_documents(
        self,
        texts: list[str],
    ) -> NDArray[np.float32]:
        """Generate embeddings for document passages."""

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        passages = [f"passage: {text}" for text in texts]

        return self._encode(
            passages,
            show_progress=True,
        )

    def encode_query(
        self,
        query: str,
    ) -> NDArray[np.float32]:
        """Generate an embedding for a search query."""

        embeddings = self._encode([f"query: {query}"])

        return embeddings[0]
