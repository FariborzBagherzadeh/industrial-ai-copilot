from industrial_ai_copilot.rag.context import build_context
from industrial_ai_copilot.rag.llm import LLMProvider
from industrial_ai_copilot.rag.models import (
    GeneratedAnswer,
    RAGAnswer,
    Source,
)
from industrial_ai_copilot.retrieval.hybrid import HybridRetriever
from industrial_ai_copilot.retrieval.reranker import Reranker


def validate_answer(
    answer: GeneratedAnswer,
    sources: list[Source],
) -> None:
    """Validate the structure and citations of an answer."""

    allowed_ids = {source.source_id for source in sources}

    if not answer.answerable:
        if answer.claims:
            raise ValueError("An unanswerable response must not contain claims")

        return

    if not answer.claims:
        raise ValueError("An answerable response must contain claims")

    for claim in answer.claims:
        if not claim.text.strip():
            raise ValueError("Claim text cannot be empty")

        if not claim.source_ids:
            raise ValueError("Every claim must contain citations")

        invalid_ids = set(claim.source_ids) - allowed_ids

        if invalid_ids:
            raise ValueError(f"Invalid source IDs: {sorted(invalid_ids)}")


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        llm: LLMProvider,
        candidate_k: int = 20,
        top_k: int = 5,
        token_budget: int = 2000,
    ) -> None:
        if not 1 <= top_k <= candidate_k:
            raise ValueError("Require 1 <= top_k <= candidate_k")

        if token_budget < 1:
            raise ValueError("token_budget must be positive")

        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.token_budget = token_budget

    def answer(self, question: str) -> RAGAnswer:
        if not question.strip():
            raise ValueError("Question cannot be empty")

        # 1. Retrieve candidates.
        candidates = self.retriever.search(
            query=question,
            top_k=self.candidate_k,
        )

        # 2. Rerank retrieved candidates.
        ranked_results = self.reranker.rerank(
            query=question,
            candidates=candidates,
            top_k=self.top_k,
        )

        # 3. Construct the context.
        context = build_context(
            results=ranked_results,
            token_budget=self.token_budget,
        )

        # 4. Avoid calling the LLM without evidence.
        if not context.sources:
            return RAGAnswer(
                answerable=False,
                claims=[],
                sources=[],
                context_tokens=0,
            )

        # 5. Generate a structured answer.
        generation = self.llm.generate(
            question=question,
            context=context.content,
        )

        # 6. Validate citations.
        validate_answer(
            answer=generation.answer,
            sources=context.sources,
        )

        # 7. Resolve cited sources.
        cited_ids = {
            source_id
            for claim in generation.answer.claims
            for source_id in claim.source_ids
        }

        cited_sources = [
            source for source in context.sources if source.source_id in cited_ids
        ]

        # 8. Return the final response.
        return RAGAnswer(
            answerable=generation.answer.answerable,
            claims=generation.answer.claims,
            sources=cited_sources,
            context_tokens=context.token_count,
            input_tokens=generation.input_tokens,
            output_tokens=generation.output_tokens,
        )
