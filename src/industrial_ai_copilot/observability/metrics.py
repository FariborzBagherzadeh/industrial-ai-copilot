from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
)

LATENCY_BUCKETS = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2,
    3,
    5,
    7.5,
    10,
    15,
    30,
    60,
    120,
)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()

        self.http_requests = Counter(
            "copilot_http_requests_total",
            "Completed question-answering HTTP requests",
            labelnames=["status"],
            registry=self.registry,
        )

        self.http_latency = Histogram(
            "copilot_http_request_duration_seconds",
            "Question-answering HTTP request duration",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )

        self.active_requests = Gauge(
            "copilot_active_requests",
            "Number of active question-answering HTTP requests",
            registry=self.registry,
        )

        self.stage_latency = Histogram(
            "copilot_rag_stage_duration_seconds",
            "Duration of individual RAG pipeline stages",
            labelnames=["stage", "outcome"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )

        self.rag_results = Counter(
            "copilot_rag_results_total",
            "RAG pipeline outcomes",
            labelnames=["outcome"],
            registry=self.registry,
        )

        self.tokens = Counter(
            "copilot_tokens_total",
            "Recorded language model token usage",
            labelnames=["direction"],
            registry=self.registry,
        )

        for stage in (
            "retrieval",
            "reranking",
            "generation",
        ):
            for outcome in ("success", "error"):
                self.stage_latency.labels(
                    stage=stage,
                    outcome=outcome,
                )

        for outcome in (
            "answered",
            "abstained",
            "error",
        ):
            self.rag_results.labels(outcome=outcome)

        for direction in ("input", "output"):
            self.tokens.labels(direction=direction)


METRICS = Metrics()
