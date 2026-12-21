import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter

from industrial_ai_copilot.chunking.storage import read_chunks
from industrial_ai_copilot.database.vector_store import PgVectorStore
from industrial_ai_copilot.evaluation.dataset import (
    create_starter_dataset,
    load_dataset,
)
from industrial_ai_copilot.evaluation.metrics import calculate_metrics
from industrial_ai_copilot.retrieval.bm25 import BM25Retriever
from industrial_ai_copilot.retrieval.embeddings import (
    MODEL_NAME,
    EmbeddingModel,
)
from industrial_ai_copilot.retrieval.hybrid import (
    reciprocal_rank_fusion,
)
from industrial_ai_copilot.retrieval.models import SearchResult
from industrial_ai_copilot.retrieval.pgvector_retriever import (
    PgVectorRetriever,
)
from industrial_ai_copilot.retrieval.reranker import (
    RERANKER_MODEL_NAME,
    CrossEncoderScorer,
    Reranker,
)


def extract_pages(
    results: Sequence[SearchResult],
) -> list[tuple[str, int]]:
    return [
        (
            result.chunk.document_name,
            result.chunk.page_number,
        )
        for result in results
    ]


def inspect_pages(chunks, term: str) -> None:
    """Help locate source pages for manual annotation."""

    seen = set()

    for chunk in chunks:
        page = (
            chunk.document_name,
            chunk.page_number,
        )

        if page in seen:
            continue

        if term.casefold() not in chunk.text.casefold():
            continue

        seen.add(page)

        print("-" * 60)
        print(f"Document: {chunk.document_name}")
        print(f"Page: {chunk.page_number}")
        print(f"Text: {chunk.text}\n")

    print(f"Matching pages: {len(seen)}")


def benchmark_query(
    query,
    bm25,
    semantic,
    reranker,
    candidate_k,
    top_k,
):
    # Sparse retrieval
    start = perf_counter()

    sparse_results = bm25.search(
        query=query,
        top_k=candidate_k,
    )

    sparse_time = perf_counter() - start

    # Dense retrieval
    start = perf_counter()

    dense_results = semantic.search(
        query=query,
        top_k=candidate_k,
    )

    dense_time = perf_counter() - start

    # Hybrid retrieval
    start = perf_counter()

    hybrid_results = reciprocal_rank_fusion(
        bm25_results=sparse_results,
        semantic_results=dense_results,
        top_k=candidate_k,
        rank_constant=60,
    )

    fusion_time = perf_counter() - start

    hybrid_time = sparse_time + dense_time + fusion_time

    # Reranking
    start = perf_counter()

    reranked_results = reranker.rerank(
        query=query,
        candidates=hybrid_results,
        top_k=top_k,
    )

    reranking_time = perf_counter() - start

    return {
        "bm25": (
            sparse_results[:top_k],
            sparse_time,
        ),
        "semantic": (
            dense_results[:top_k],
            dense_time,
        ),
        "hybrid": (
            hybrid_results[:top_k],
            hybrid_time,
        ),
        "reranked": (
            reranked_results,
            hybrid_time + reranking_time,
        ),
    }, hybrid_results


def summarize(records: list[dict]) -> dict:
    summary = {}

    for method in (
        "bm25",
        "semantic",
        "hybrid",
        "reranked",
    ):
        rows = [record for record in records if record["method"] == method]

        latencies = sorted(row["latency_ms"] for row in rows)

        p95_index = ceil(0.95 * len(latencies)) - 1

        summary[method] = {
            "precision": mean(row["precision"] for row in rows),
            "recall": mean(row["recall"] for row in rows),
            "hit_rate": mean(row["hit_rate"] for row in rows),
            "mrr": mean(row["reciprocal_rank"] for row in rows),
            "ndcg": mean(row["ndcg"] for row in rows),
            "mean_latency_ms": mean(latencies),
            "p95_latency_ms": latencies[p95_index],
            "questions": len(rows),
        }

    return summary


def print_summary(summary: dict, top_k: int) -> None:
    print(f"\nRetrieval evaluation @ {top_k}")
    print("-" * 92)

    print(
        f"{'Method':<12}"
        f"{'Precision':>10}"
        f"{'Recall':>10}"
        f"{'Hit Rate':>10}"
        f"{'MRR':>10}"
        f"{'nDCG':>10}"
        f"{'Mean ms':>14}"
        f"{'P95 ms':>14}"
    )

    print("-" * 92)

    for method, row in summary.items():
        print(
            f"{method:<12}"
            f"{row['precision']:>10.3f}"
            f"{row['recall']:>10.3f}"
            f"{row['hit_rate']:>10.3f}"
            f"{row['mrr']:>10.3f}"
            f"{row['ndcg']:>10.3f}"
            f"{row['mean_latency_ms']:>14.1f}"
            f"{row['p95_latency_ms']:>14.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")

    actions = parser.add_mutually_exclusive_group()

    actions.add_argument(
        "--prepare",
        action="store_true",
    )

    actions.add_argument(
        "--inspect",
        type=str,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/retrieval_dataset.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/retrieval_results.json"),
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
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    if args.prepare:
        create_starter_dataset(args.dataset)
        print(f"Created: {args.dataset}")
        return

    chunks = read_chunks(args.chunks)

    if args.inspect is not None:
        if not args.inspect.strip():
            parser.error("Inspection term cannot be empty")

        inspect_pages(chunks, args.inspect)
        return

    if not 1 <= args.top_k <= args.candidate_k:
        parser.error("Require 1 <= top-k <= candidate-k")

    questions = load_dataset(args.dataset)

    available_pages = {(chunk.document_name, chunk.page_number) for chunk in chunks}

    for question in questions:
        missing = question.relevant_pages - available_pages

        if missing:
            raise ValueError(
                f"{question.question_id}: Unknown pages: {sorted(missing)}"
            )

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

    bm25 = BM25Retriever(chunks)

    semantic = PgVectorRetriever(
        store=store,
        encoder=encoder,
        exact=True,
    )

    print("Loading reranking model...")

    reranker = Reranker(
        CrossEncoderScorer(
            device=args.device,
            batch_size=8,
        )
    )

    print("Warming up retrieval models...")

    benchmark_query(
        questions[0].question,
        bm25,
        semantic,
        reranker,
        args.candidate_k,
        args.top_k,
    )

    records = []
    candidate_recalls = []

    for index, question in enumerate(
        questions,
        start=1,
    ):
        print(f"[{index}/{len(questions)}] {question.question}")

        outputs, hybrid_candidates = benchmark_query(
            question.question,
            bm25,
            semantic,
            reranker,
            args.candidate_k,
            args.top_k,
        )

        candidate_metrics = calculate_metrics(
            extract_pages(hybrid_candidates),
            question.relevant_pages,
            k=args.candidate_k,
        )

        candidate_recalls.append(candidate_metrics.recall)

        for method, (results, latency) in outputs.items():
            retrieved_pages = extract_pages(results)

            metrics = calculate_metrics(
                retrieved_pages,
                question.relevant_pages,
                k=args.top_k,
            )

            records.append(
                {
                    "question_id": question.question_id,
                    "question": question.question,
                    "language": question.language,
                    "method": method,
                    "relevant_pages": sorted(question.relevant_pages),
                    "retrieved_pages": retrieved_pages,
                    "latency_ms": latency * 1000,
                    **asdict(metrics),
                }
            )

    summary = summarize(records)

    print_summary(summary, args.top_k)

    print(
        f"\nHybrid candidate Recall@{args.candidate_k}: {mean(candidate_recalls):.3f}"
    )

    report = {
        "configuration": {
            "dataset": str(args.dataset),
            "chunk_file": str(args.chunks),
            "collection_id": collection_id,
            "embedding_model": MODEL_NAME,
            "reranker_model": RERANKER_MODEL_NAME,
            "device": args.device,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "rank_constant": 60,
            "exact_search": True,
        },
        "candidate_recall": mean(candidate_recalls),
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
