from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from industrial_ai_copilot.api.main import create_app
from industrial_ai_copilot.api.service import ServiceRuntime
from industrial_ai_copilot.rag.models import (
    Claim,
    RAGAnswer,
    Source,
)


class FakePipeline:
    def __init__(self):
        self.calls = 0

    def answer(self, question: str) -> RAGAnswer:
        self.calls += 1

        if question == "fail":
            raise RuntimeError("Simulated failure")

        if question == "unknown":
            return RAGAnswer(
                answerable=False,
                claims=[],
                sources=[],
                context_tokens=0,
            )

        return RAGAnswer(
            answerable=True,
            claims=[
                Claim(
                    text="LinuxCNC controls CNC machines.",
                    source_ids=["S1"],
                )
            ],
            sources=[
                Source(
                    source_id="S1",
                    chunk_id="chunk-1",
                    document_name="LinuxCNC.pdf",
                    page_number=5,
                    text="LinuxCNC controls CNC machines.",
                )
            ],
            context_tokens=100,
            input_tokens=200,
            output_tokens=30,
        )


@pytest.fixture
def fake_runtime():
    return ServiceRuntime(
        pipeline=FakePipeline(),
        check_ready=lambda: None,
    )


@pytest.fixture
def client(fake_runtime):
    @contextmanager
    def factory():
        yield fake_runtime

    app = create_app(runtime_factory=factory)

    with TestClient(app) as test_client:
        yield test_client


def test_liveness(client):
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness(client):
    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_ask_question(client):
    response = client.post(
        "/api/v1/ask",
        json={"question": "What is LinuxCNC?"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["answerable"] is True
    assert len(result["claims"]) == 1
    assert result["request_id"]


def test_source_metadata(client):
    response = client.post(
        "/api/v1/ask",
        json={"question": "What is LinuxCNC?"},
    )

    source = response.json()["sources"][0]

    assert source["source_id"] == "S1"
    assert source["document_name"] == "LinuxCNC.pdf"
    assert source["page_number"] == 5


def test_token_usage(client):
    response = client.post(
        "/api/v1/ask",
        json={"question": "What is LinuxCNC?"},
    )

    assert response.json()["usage"] == {
        "context_tokens": 100,
        "input_tokens": 200,
        "output_tokens": 30,
    }


@pytest.mark.parametrize(
    "question",
    ["", "   ", "a" * 2001],
)
def test_invalid_question(
    client,
    fake_runtime,
    question,
):
    response = client.post(
        "/api/v1/ask",
        json={"question": question},
    )

    assert response.status_code == 422
    assert fake_runtime.pipeline.calls == 0


def test_missing_question(client):
    response = client.post(
        "/api/v1/ask",
        json={},
    )

    assert response.status_code == 422


def test_unexpected_field(client):
    response = client.post(
        "/api/v1/ask",
        json={
            "question": "What is LinuxCNC?",
            "unexpected": True,
        },
    )

    assert response.status_code == 422


def test_abstention(client):
    response = client.post(
        "/api/v1/ask",
        json={"question": "unknown"},
    )

    result = response.json()

    assert response.status_code == 200
    assert result["answerable"] is False
    assert result["claims"] == []
    assert result["sources"] == []


def test_internal_error(client):
    response = client.post(
        "/api/v1/ask",
        json={"question": "fail"},
    )

    assert response.status_code == 500

    assert response.json()["detail"] == ("Internal processing error")


def test_slot_released_after_failure(client):
    client.post(
        "/api/v1/ask",
        json={"question": "fail"},
    )

    response = client.post(
        "/api/v1/ask",
        json={"question": "What is LinuxCNC?"},
    )

    assert response.status_code == 200


def test_overloaded_service(
    client,
    fake_runtime,
):
    fake_runtime.inference_slot.acquire()

    try:
        response = client.post(
            "/api/v1/ask",
            json={"question": "What is LinuxCNC?"},
        )

        assert response.status_code == 503
        assert response.headers["Retry-After"] == "2"

    finally:
        fake_runtime.inference_slot.release()


def test_database_unavailable(
    client,
    fake_runtime,
):
    def failing_check():
        raise RuntimeError("Database unavailable")

    fake_runtime.check_ready = failing_check

    readiness = client.get("/health/ready")
    liveness = client.get("/health/live")

    assert readiness.status_code == 503
    assert liveness.status_code == 200


def test_application_lifecycle(fake_runtime):
    events = []

    @contextmanager
    def factory():
        events.append("startup")

        try:
            yield fake_runtime
        finally:
            events.append("shutdown")

    app = create_app(runtime_factory=factory)

    with TestClient(app) as client:
        client.get("/health/live")
        client.get("/health/live")

        assert events == ["startup"]

    assert events == [
        "startup",
        "shutdown",
    ]
