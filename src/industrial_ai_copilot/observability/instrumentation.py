from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from time import perf_counter

from industrial_ai_copilot.observability.metrics import (
    METRICS,
    Metrics,
)
from industrial_ai_copilot.rag.llm import LLMProvider
from industrial_ai_copilot.rag.models import (
    GenerationResult,
    RAGAnswer,
)
from industrial_ai_copilot.rag.pipeline import RAGPipeline
from industrial_ai_copilot.retrieval.hybrid import HybridRetriever
from industrial_ai_copilot.retrieval.models import SearchResult
from industrial_ai_copilot.retrieval.reranker import Reranker


@contextmanager
def observe_stage(
    stage: str,
    metrics: Metrics = METRICS,
) -> Iterator[None]:
    start = perf_counter()
    outcome = "success"

    try:
        yield

    except Exception:
        outcome = "error"
        raise

    finally:
        elapsed = perf_counter() - start

        metrics.stage_latency.labels(
            stage=stage,
            outcome=outcome,
        ).observe(elapsed)


class TimedRetriever:
    def __init__(
        self,
        retriever: HybridRetriever,
        metrics: Metrics = METRICS,
    ) -> None:
        self.retriever = retriever
        self.metrics = metrics

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        with observe_stage(
            "retrieval",
            self.metrics,
        ):
            return self.retriever.search(
                query=query,
                top_k=top_k,
            )


class TimedReranker:
    def __init__(
        self,
        reranker: Reranker,
        metrics: Metrics = METRICS,
    ) -> None:
        self.reranker = reranker
        self.metrics = metrics

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        with observe_stage(
            "reranking",
            self.metrics,
        ):
            return self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=top_k,
            )


class TimedLLM:
    def __init__(
        self,
        llm: LLMProvider,
        metrics: Metrics = METRICS,
    ) -> None:
        self.llm = llm
        self.metrics = metrics

    def generate(
        self,
        question: str,
        context: str,
    ) -> GenerationResult:
        with observe_stage(
            "generation",
            self.metrics,
        ):
            result = self.llm.generate(
                question=question,
                context=context,
            )

        self.metrics.tokens.labels(direction="input").inc(result.input_tokens)

        self.metrics.tokens.labels(direction="output").inc(result.output_tokens)

        return result


class InstrumentedPipeline:
    def __init__(
        self,
        pipeline: RAGPipeline,
        metrics: Metrics = METRICS,
    ) -> None:
        self.pipeline = pipeline
        self.metrics = metrics

    def answer(
        self,
        question: str,
    ) -> RAGAnswer:
        try:
            answer = self.pipeline.answer(question)

        except Exception:
            self.metrics.rag_results.labels(outcome="error").inc()

            raise

        outcome = "answered" if answer.answerable else "abstained"

        self.metrics.rag_results.labels(outcome=outcome).inc()

        return answer
