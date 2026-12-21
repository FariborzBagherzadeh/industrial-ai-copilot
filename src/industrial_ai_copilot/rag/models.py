from dataclasses import dataclass

from pydantic import BaseModel


@dataclass(frozen=True)
class Source:
    source_id: str
    chunk_id: str
    document_name: str
    page_number: int
    text: str


@dataclass
class Context:
    sources: list[Source]
    content: str
    token_count: int


class Claim(BaseModel):
    """An individual statement supported by sources."""

    text: str
    source_ids: list[str]


class GeneratedAnswer(BaseModel):
    """Structured output expected from the LLM."""

    answerable: bool
    claims: list[Claim]


@dataclass
class GenerationResult:
    answer: GeneratedAnswer
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class RAGAnswer:
    answerable: bool
    claims: list[Claim]
    sources: list[Source]
    context_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
