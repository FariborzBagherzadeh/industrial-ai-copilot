import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from functools import lru_cache

import tiktoken

from industrial_ai_copilot.rag.models import Context, Source
from industrial_ai_copilot.retrieval.models import SearchResult


@lru_cache(maxsize=1)
def get_tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def estimate_tokens(text: str) -> int:
    tokenizer = get_tokenizer()

    return len(tokenizer.encode_ordinary(text))


def serialize_sources(sources: list[Source]) -> str:
    return json.dumps(
        [asdict(source) for source in sources],
        ensure_ascii=False,
    )


def build_context(
    results: Sequence[SearchResult],
    token_budget: int = 2000,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> Context:
    """Build a bounded context from ranked search results."""

    if token_budget < 1:
        raise ValueError("token_budget must be positive")

    sources: list[Source] = []
    seen_ids: set[str] = set()

    for result in results:
        chunk = result.chunk

        if chunk.chunk_id in seen_ids:
            continue

        if not chunk.text.strip():
            continue

        source = Source(
            source_id=f"S{len(sources) + 1}",
            chunk_id=chunk.chunk_id,
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            text=chunk.text,
        )

        candidate_sources = [*sources, source]

        candidate_content = serialize_sources(candidate_sources)

        if count_tokens(candidate_content) > token_budget:
            continue

        sources.append(source)
        seen_ids.add(chunk.chunk_id)

    content = serialize_sources(sources)

    return Context(
        sources=sources,
        content=content,
        token_count=count_tokens(content) if sources else 0,
    )
