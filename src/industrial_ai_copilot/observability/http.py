from time import perf_counter

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    generate_latest,
)

from industrial_ai_copilot.observability.metrics import (
    METRICS,
    Metrics,
)


def install_metrics(
    app: FastAPI,
    metrics: Metrics = METRICS,
) -> None:
    @app.middleware("http")
    async def monitor_requests(
        request: Request,
        call_next,
    ):
        if request.url.path != "/api/v1/ask":
            return await call_next(request)

        start = perf_counter()

        metrics.active_requests.inc()

        status = 500

        try:
            response = await call_next(request)

            status = response.status_code

            return response

        finally:
            elapsed = perf_counter() - start

            metrics.active_requests.dec()

            metrics.http_requests.labels(status=str(status)).inc()

            metrics.http_latency.observe(elapsed)

    @app.get(
        "/metrics",
        include_in_schema=False,
    )
    def expose_metrics() -> Response:
        return Response(
            content=generate_latest(metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )
