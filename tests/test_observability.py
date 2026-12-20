import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from industrial_ai_copilot.observability.http import (
    install_metrics,
)
from industrial_ai_copilot.observability.instrumentation import (
    TimedLLM,
    observe_stage,
)
from industrial_ai_copilot.observability.metrics import Metrics
from industrial_ai_copilot.rag.models import (
    GeneratedAnswer,
    GenerationResult,
)


def test_stage_success():
    metrics = Metrics()

    with observe_stage("retrieval", metrics):
        pass

    count = metrics.registry.get_sample_value(
        "copilot_rag_stage_duration_seconds_count",
        {
            "stage": "retrieval",
            "outcome": "success",
        },
    )

    assert count == 1


def test_stage_failure():
    metrics = Metrics()

    with pytest.raises(RuntimeError), observe_stage("generation", metrics):
        raise RuntimeError("Simulated failure")

    count = metrics.registry.get_sample_value(
        "copilot_rag_stage_duration_seconds_count",
        {
            "stage": "generation",
            "outcome": "error",
        },
    )

    assert count == 1


class FakeLLM:
    def generate(self, question, context):
        return GenerationResult(
            answer=GeneratedAnswer(
                answerable=False,
                claims=[],
            ),
            input_tokens=100,
            output_tokens=20,
        )


def test_token_tracking():
    metrics = Metrics()

    llm = TimedLLM(
        FakeLLM(),
        metrics,
    )

    llm.generate("Example question", "[]")

    assert (
        metrics.registry.get_sample_value(
            "copilot_tokens_total",
            {"direction": "input"},
        )
        == 100
    )

    assert (
        metrics.registry.get_sample_value(
            "copilot_tokens_total",
            {"direction": "output"},
        )
        == 20
    )


@pytest.fixture
def monitored_app():
    metrics = Metrics()

    app = FastAPI()

    @app.post("/api/v1/ask")
    def ask():
        return {"answerable": True}

    @app.get("/health/live")
    def health():
        return {"status": "alive"}

    install_metrics(app, metrics)

    return app, metrics


def test_http_request_count(monitored_app):
    app, metrics = monitored_app

    with TestClient(app) as client:
        client.post("/api/v1/ask")

    assert (
        metrics.registry.get_sample_value(
            "copilot_http_requests_total",
            {"status": "200"},
        )
        == 1
    )


def test_active_requests_released(monitored_app):
    app, metrics = monitored_app

    with TestClient(app) as client:
        client.post("/api/v1/ask")

    assert metrics.registry.get_sample_value("copilot_active_requests") == 0


def test_health_request_excluded(monitored_app):
    app, metrics = monitored_app

    with TestClient(app) as client:
        client.get("/health/live")

    assert (
        metrics.registry.get_sample_value(
            "copilot_http_requests_total",
            {"status": "200"},
        )
        is None
    )


def test_metrics_endpoint(monitored_app):
    app, _ = monitored_app

    with TestClient(app) as client:
        client.post("/api/v1/ask")

        response = client.get("/metrics")

    assert response.status_code == 200
    assert "copilot_http_requests_total" in response.text
    assert "copilot_tokens_total" in response.text
