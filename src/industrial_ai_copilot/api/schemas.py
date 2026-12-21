from pydantic import BaseModel, ConfigDict, Field

from industrial_ai_copilot.rag.models import Claim


class AskRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question in English or German",
    )


class SourceResponse(BaseModel):
    source_id: str
    chunk_id: str
    document_name: str
    page_number: int
    text: str


class UsageResponse(BaseModel):
    context_tokens: int
    input_tokens: int
    output_tokens: int


class AskResponse(BaseModel):
    request_id: str
    answerable: bool
    claims: list[Claim]
    sources: list[SourceResponse]
    usage: UsageResponse
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
