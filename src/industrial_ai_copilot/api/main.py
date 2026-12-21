import logging
from collections.abc import Callable
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
)
from dataclasses import asdict
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    RateLimitError,
)
from psycopg import OperationalError

from industrial_ai_copilot.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    SourceResponse,
    UsageResponse,
)
from industrial_ai_copilot.api.service import (
    ServiceRuntime,
    build_runtime,
)
from industrial_ai_copilot.observability.http import (
    install_metrics,
)

logger = logging.getLogger(__name__)


def create_app(
    runtime_factory: Callable[
        [], AbstractContextManager[ServiceRuntime]
    ] = build_runtime,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting Industrial AI Copilot")

        with runtime_factory() as runtime:
            app.state.runtime = runtime

            logger.info("RAG pipeline initialized")

            try:
                yield
            finally:
                app.state.runtime = None

                logger.info("Shutting down RAG pipeline")

    app = FastAPI(
        title="Industrial AI Copilot",
        description=(
            "A bilingual RAG assistant for industrial technical documentation."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get(
        "/health/live",
        response_model=HealthResponse,
        tags=["Health"],
    )
    def liveness() -> HealthResponse:
        return HealthResponse(status="alive")

    @app.get(
        "/health/ready",
        response_model=HealthResponse,
        tags=["Health"],
    )
    def readiness(request: Request) -> HealthResponse:
        runtime = getattr(
            request.app.state,
            "runtime",
            None,
        )

        if runtime is None:
            raise HTTPException(
                status_code=503,
                detail="Service is not initialized",
            )

        try:
            runtime.check_ready()
        except Exception as exc:
            logger.warning(
                "Readiness check failed: %s",
                type(exc).__name__,
            )

            raise HTTPException(
                status_code=503,
                detail="Database is unavailable",
            ) from exc

        return HealthResponse(status="ready")

    @app.post(
        "/api/v1/ask",
        response_model=AskResponse,
        tags=["Questions"],
    )
    def ask(
        body: AskRequest,
        request: Request,
    ) -> AskResponse:
        runtime = getattr(
            request.app.state,
            "runtime",
            None,
        )

        if runtime is None:
            raise HTTPException(
                status_code=503,
                detail="Service is not initialized",
            )

        request_id = str(uuid4())

        error_headers = {
            "X-Request-ID": request_id,
        }

        acquired = runtime.inference_slot.acquire(blocking=False)

        if not acquired:
            raise HTTPException(
                status_code=503,
                detail="Service is busy. Please retry.",
                headers={
                    **error_headers,
                    "Retry-After": "2",
                },
            )

        start = perf_counter()

        try:
            answer = runtime.pipeline.answer(body.question)

            latency_ms = (perf_counter() - start) * 1000

            response = AskResponse(
                request_id=request_id,
                answerable=answer.answerable,
                claims=answer.claims,
                sources=[SourceResponse(**asdict(source)) for source in answer.sources],
                usage=UsageResponse(
                    context_tokens=answer.context_tokens,
                    input_tokens=answer.input_tokens,
                    output_tokens=answer.output_tokens,
                ),
                latency_ms=round(latency_ms, 2),
            )

            logger.info(
                "Request completed: id=%s latency_ms=%.2f answerable=%s",
                request_id,
                latency_ms,
                answer.answerable,
            )

            return response

        except APITimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail="Language model request timed out",
                headers=error_headers,
            ) from exc

        except (
            APIConnectionError,
            RateLimitError,
            OperationalError,
        ) as exc:
            logger.warning(
                "Dependency unavailable: id=%s type=%s",
                request_id,
                type(exc).__name__,
            )

            raise HTTPException(
                status_code=503,
                detail="A required service is unavailable",
                headers=error_headers,
            ) from exc

        except APIError as exc:
            logger.warning(
                "Language model API error: id=%s type=%s",
                request_id,
                type(exc).__name__,
            )

            raise HTTPException(
                status_code=502,
                detail="Language model provider error",
                headers=error_headers,
            ) from exc

        except Exception as exc:
            logger.error(
                "Request failed: id=%s type=%s",
                request_id,
                type(exc).__name__,
            )

            raise HTTPException(
                status_code=500,
                detail="Internal processing error",
                headers=error_headers,
            ) from exc

        finally:
            runtime.inference_slot.release()

    install_metrics(app)
    return app


app = create_app()
