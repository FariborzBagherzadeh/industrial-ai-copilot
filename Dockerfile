# syntax=docker/dockerfile:1

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest \
    /uv /bin/uv

WORKDIR /app

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY src ./src

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /model-cache/huggingface \
    && mkdir -p /model-cache/tiktoken \
    && chown -R appuser:appuser /model-cache

ENV HF_HOME=/model-cache/huggingface \
    TIKTOKEN_CACHE_DIR=/model-cache/tiktoken

USER appuser

EXPOSE 8000

CMD ["uvicorn", "industrial_ai_copilot.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]