import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from pydantic import BaseModel

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.database.vector_store import PgVectorStore
from industrial_ai_copilot.evaluation.generation_judge import (
    GenerationJudge,
    score_review,
)
from industrial_ai_copilot.rag.llm import OpenAIProvider
from industrial_ai_copilot.rag.pipeline import RAGPipeline
from industrial_ai_copilot.retrieval.bm25 import BM25Retriever
from industrial_ai_copilot.retrieval.embeddings import (
    MODEL_NAME,
    EmbeddingModel,
)
from industrial_ai_copilot.retrieval.hybrid import HybridRetriever
from industrial_ai_copilot.retrieval.models import SearchResult
from industrial_ai_copilot.retrieval.pgvector_retriever import (
    PgVectorRetriever,
)
from industrial_ai_copilot.retrieval.reranker import (
    CrossEncoderScorer,
    Reranker,
)


class GenerationCase(BaseModel):
    question_id: str
    question: str
    language: str
    expected_answerable: bool
    reference_facts: list[str]


class PassthroughReranker:
    """Preserve the original retrieval ranking."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        return list(candidates[:top_k])


def load_cases(path: Path) -> list[GenerationCase]:
    with path.open(encoding="utf-8") as file:
        records = json.load(file)

    cases = [GenerationCase.model_validate(record) for record in records]

    if not cases:
        raise ValueError("Generation dataset is empty")

    seen_ids = set()

    for case in cases:
        if case.question_id in seen_ids:
            raise ValueError(f"Duplicate ID: {case.question_id}")

        if not case.question.strip():
            raise ValueError("Question cannot be empty")

        if case.expected_answerable and not case.reference_facts:
            raise ValueError(f"{case.question_id}: missing reference facts")

        if not case.expected_answerable and case.reference_facts:
            raise ValueError(f"{case.question_id}: unexpected reference facts")

        if any(not fact.strip() for fact in case.reference_facts):
            raise ValueError("Reference fact cannot be empty")

        seen_ids.add(case.question_id)

    return cases


def build_pipeline(args, llm) -> RAGPipeline:
    chunks = read_chunks(args.chunks)

    collection_id = args.collection or args.chunks.stem

    store = PgVectorStore(
        collection_id=collection_id,
        embedding_model=MODEL_NAME,
    )

    local_ids = {chunk.chunk_id for chunk in chunks}

    if local_ids != store.get_existing_ids():
        raise RuntimeError("Local chunks and database collection do not match")

    print("Loading embedding model...")

    encoder = EmbeddingModel(
        device=args.device,
        batch_size=8,
    )

    semantic = PgVectorRetriever(
        store=store,
        encoder=encoder,
        exact=True,
    )

    if args.mode == "semantic":
        retriever = semantic
    else:
        retriever = HybridRetriever(
            bm25_retriever=BM25Retriever(chunks),
            semantic_retriever=semantic,
            candidate_k=args.candidate_k,
        )

    if args.mode == "reranked":
        print("Loading reranking model...")

        reranker = Reranker(
            CrossEncoderScorer(
                device=args.device,
                batch_size=8,
            )
        )
    else:
        reranker = PassthroughReranker()

    return RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
        token_budget=args.token_budget,
    )


def evaluate_case(
    case: GenerationCase,
    pipeline: RAGPipeline,
    judge: GenerationJudge,
) -> dict:
    record = {
        "question_id": case.question_id,
        "question": case.question,
        "language": case.language,
        "expected_answerable": case.expected_answerable,
        "reference_facts": case.reference_facts,
        "actual_answerable": None,
        "status": "ok",
        "strict_pass": False,
        "reference_fact_coverage": None,
        "faithfulness": None,
        "answer_relevance": None,
        "latency_ms": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "judge_input_tokens": 0,
        "judge_output_tokens": 0,
    }

    # Generate the answer.
    start = perf_counter()

    try:
        answer = pipeline.answer(case.question)
    except Exception as exc:  # noqa: BLE001
        record["status"] = "generation_error"
        record["error_type"] = type(exc).__name__

        return record

    record["latency_ms"] = (perf_counter() - start) * 1000

    record["actual_answerable"] = answer.answerable

    record["claims"] = [claim.model_dump() for claim in answer.claims]

    record["sources"] = [asdict(source) for source in answer.sources]

    record["input_tokens"] = answer.input_tokens
    record["output_tokens"] = answer.output_tokens

    # Evaluate expected abstention deterministically.
    if not case.expected_answerable:
        record["strict_pass"] = not answer.answerable

        return record

    # Incorrect abstention on an answerable question.
    if not answer.answerable:
        record["reference_fact_coverage"] = 0.0

        return record

    # Judge generated claims.
    try:
        judgment = judge.grade(
            question=case.question,
            reference_facts=case.reference_facts,
            answer=answer,
        )

        record["judge_input_tokens"] = judgment.input_tokens

        record["judge_output_tokens"] = judgment.output_tokens

        scores = score_review(
            review=judgment.review,
            fact_count=len(case.reference_facts),
            claim_count=len(answer.claims),
        )

        record.update(scores)

        record["judge_review"] = judgment.review.model_dump()

    except Exception as exc:  # noqa: BLE001
        record["status"] = "judge_error"
        record["error_type"] = type(exc).__name__

    return record


def average_metric(
    records: list[dict],
    field: str,
) -> float | None:
    values = [record[field] for record in records if record.get(field) is not None]

    return mean(values) if values else None


def summarize(records: list[dict]) -> dict:
    answerable = [record for record in records if record["expected_answerable"]]

    unanswerable = [record for record in records if not record["expected_answerable"]]

    correct_answerability = sum(
        record["actual_answerable"] == record["expected_answerable"]
        for record in records
    )

    correct_abstentions = sum(
        record["actual_answerable"] is False for record in unanswerable
    )

    false_answers = sum(record["actual_answerable"] is True for record in unanswerable)

    evaluated_claims = sum(record.get("total_claims", 0) for record in records)

    supported_claims = sum(record.get("supported_claims", 0) for record in records)

    return {
        "questions": len(records),
        "answerability_accuracy": (correct_answerability / len(records)),
        "correct_abstention_rate": (
            correct_abstentions / len(unanswerable) if unanswerable else None
        ),
        "false_answer_rate": (
            false_answers / len(unanswerable) if unanswerable else None
        ),
        "mean_reference_fact_coverage": average_metric(
            answerable,
            "reference_fact_coverage",
        ),
        "mean_faithfulness": average_metric(
            answerable,
            "faithfulness",
        ),
        "mean_answer_relevance": average_metric(
            answerable,
            "answer_relevance",
        ),
        "claim_support_rate": (
            supported_claims / evaluated_claims if evaluated_claims else None
        ),
        "evaluated_claims": evaluated_claims,
        "strict_pass_rate": (
            sum(record["strict_pass"] for record in records) / len(records)
        ),
        "mean_latency_ms": average_metric(
            records,
            "latency_ms",
        ),
        "generation_errors": sum(
            record["status"] == "generation_error" for record in records
        ),
        "judge_errors": sum(record["status"] == "judge_error" for record in records),
        "evaluated_coverage_questions": sum(
            record["reference_fact_coverage"] is not None for record in answerable
        ),
        "total_input_tokens": sum(record["input_tokens"] for record in records),
        "total_output_tokens": sum(record["output_tokens"] for record in records),
        "judge_input_tokens": sum(record["judge_input_tokens"] for record in records),
        "judge_output_tokens": sum(record["judge_output_tokens"] for record in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG answer generation")

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/generation_dataset.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/generation_results.json"),
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks_fixed_120_20.json"),
    )

    parser.add_argument(
        "--collection",
        default=None,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--token-budget",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "semantic",
            "hybrid",
            "reranked",
        ],
        default="reranked",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= args.candidate_k:
        parser.error("Require 1 <= top-k <= candidate-k")

    if args.token_budget < 1:
        parser.error("token-budget must be positive")

    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")

    cases = load_cases(args.dataset)

    if args.limit is not None:
        cases = cases[: args.limit]

    llm = OpenAIProvider()

    judge = GenerationJudge(
        model_name=os.getenv(
            "JUDGE_MODEL",
            llm.model_name,
        ),
    )

    pipeline = build_pipeline(args, llm)

    records = []

    for index, case in enumerate(
        cases,
        start=1,
    ):
        print(f"\n[{index}/{len(cases)}] {case.question}")

        record = evaluate_case(
            case=case,
            pipeline=pipeline,
            judge=judge,
        )

        records.append(record)

        print(f"Expected: {record['expected_answerable']}")

        print(f"Actual: {record['actual_answerable']}")

        print(f"Status: {record['status']}")
        print(f"Passed: {record['strict_pass']}")

    summary = summarize(records)

    print("\nGeneration evaluation summary")
    print("-" * 60)

    for name, value in summary.items():
        if isinstance(value, float):
            print(f"{name}: {value:.3f}")
        else:
            print(f"{name}: {value}")

    report = {
        "configuration": {
            "mode": args.mode,
            "generator_model": llm.model_name,
            "judge_model": judge.model_name,
            "candidate_k": args.candidate_k,
            "top_k": args.top_k,
            "token_budget": args.token_budget,
            "dataset": str(args.dataset),
            "chunks": str(args.chunks),
            "device": args.device,
        },
        "summary": summary,
        "details": records,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
