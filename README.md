
# Industrial AI Copilot

[![CI](https://github.com/FariborzBagherzadeh/industrial-ai-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/FariborzBagherzadeh/industrial-ai-copilot/actions/workflows/ci.yml)

An end-to-end Retrieval-Augmented Generation (RAG) system for industrial technical documentation.

Industrial AI Copilot enables engineers and technicians to query technical manuals in English and German and receive evidence-grounded answers with page-level citations.

The project focuses on retrieval experimentation, LLM evaluation, reproducibility, observability and containerized AI application delivery.

## Features

- Multi-document PDF ingestion with page-level metadata
- Fixed-size and sentence-aware text chunking
- BM25 keyword retrieval
- Multilingual dense embedding retrieval
- PostgreSQL and pgvector vector storage
- Hybrid retrieval with Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Structured LLM responses with source citations
- Abstention when retrieved evidence is insufficient
- Retrieval and generation evaluation pipelines
- FastAPI backend and React frontend
- Prometheus metrics and Grafana monitoring
- Docker Compose deployment
- Automated CI and versioned container publishing to GHCR

## Application Demo

![Industrial AI Copilot interface](docs/images/copilot.png)

## Application Monitoring

![Grafana monitoring dashboard](docs/images/monitoring.png)	

## Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline knowledge indexing"]
        PDF["Technical PDF manuals"]
        ING["PDF ingestion"]
        CHUNK["Chunking and metadata"]
        EMB["Multilingual E5 embeddings"]
        PDF --> ING --> CHUNK
        CHUNK --> EMB --> DB[("PostgreSQL / pgvector")]
        CHUNK --> JSON["Processed chunks"]
    end

    subgraph Online["Online RAG inference"]
        UI["React frontend"]
        API["FastAPI"]
        QUERY["Query embedding"]
        BM25["BM25 retrieval"]
        SEM["Semantic retrieval"]
        RRF["Reciprocal Rank Fusion"]
        RERANK["Cross-encoder reranking"]
        CTX["Context construction"]
        LLM["OpenAI LLM"]
        VALID["Citation validation"]
        ANSWER["Answer or abstention"]

        UI --> API
        API --> QUERY --> SEM
        API --> BM25
        JSON --> BM25
        DB --> SEM
        BM25 --> RRF
        SEM --> RRF
        RRF --> RERANK --> CTX --> LLM
        LLM --> VALID --> ANSWER
        ANSWER --> UI
    end

    API --> MET["Prometheus"]
    MET --> GRAF["Grafana"]
```

For additional design decisions and trade-offs, see
[Architecture documentation](docs/architecture.md).

## Technology Stack

| Component           | Technology                                 |
| ------------------- | ------------------------------------------ |
| Backend             | Python 3.12, FastAPI, Pydantic             |
| Document processing | pypdf                                      |
| Embeddings          | intfloat/multilingual-e5-small             |
| Deep learning       | PyTorch, Sentence Transformers             |
| Keyword retrieval   | BM25                                       |
| Vector database     | PostgreSQL 17, pgvector                    |
| Hybrid retrieval    | Reciprocal Rank Fusion                     |
| Reranking           | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 |
| Generation          | OpenAI Responses API                       |
| Frontend            | React, TypeScript, Vite                    |
| Reverse proxy       | Nginx                                      |
| Monitoring          | Prometheus, Grafana                        |
| Testing             | Pytest, Vitest                             |
| Package management  | uv, npm                                    |
| Containerization    | Docker, Docker Compose                     |
| CI/CD               | GitHub Actions, GitHub Container Registry  |

## Retrieval Evaluation

Retrieval strategies were compared on a manually annotated
10-question evaluation dataset containing German and English queries.

Results are measured at k=5 using page-level relevance judgments.

| Method   |     Precision@5 |        Recall@5 |      Hit Rate@5 |           MRR@5 |          nDCG@5 | Mean latency |
| -------- | --------------: | --------------: | --------------: | --------------: | --------------: | -----------: |
| BM25     |           0.060 |           0.054 |           0.300 |           0.108 |           0.056 |       0.4 ms |
| Semantic |           0.220 |           0.485 |           0.800 |           0.450 |           0.364 |    2118.6 ms |
| Hybrid   |           0.120 |           0.137 |           0.600 |           0.315 |           0.146 |    2119.1 ms |
| Reranked | **0.320** | **0.607** | **0.900** | **0.608** | **0.531** |    4926.4 ms |

### Findings

- Semantic retrieval substantially outperformed keyword retrieval
  on the evaluated questions.
- Hybrid retrieval underperformed semantic retrieval with the
  selected fusion configuration.
- Cross-encoder reranking achieved the highest retrieval quality,
  at the cost of increased inference latency.
- Retrieval strategy selection should be based on measured results
  rather than assumptions.

The dataset is small and the relevance judgments are not exhaustive.
These results are preliminary and should not be generalized to
larger industrial document collections.

[Retrieval dataset](data/evaluation/retrieval_dataset.json) |
[Retrieval results](data/evaluation/retrieval_results.json)

## Generation Evaluation

A separate evaluation pipeline measures answerability, abstention,
reference fact coverage, faithfulness, relevance and claim support.

A historical 12-question local experiment produced:

| Metric                       |       Result |
| ---------------------------- | -----------: |
| Answerability accuracy       |        91.7% |
| Correct abstention rate      |         100% |
| Reference fact coverage      |        81.2% |
| Judge-assessed faithfulness  |         100% |
| Mean answer relevance        |        93.5% |
| Judge-assessed claim support |         100% |
| Strict pass rate             |        75.0% |
| Mean latency                 | 4.57 seconds |
| Evaluated claims             |           26 |

The currently committed generation report represents a separate
two-question smoke evaluation, not the complete historical run.

LLM-based judging is imperfect. These results do not establish that
the system is hallucination-free or suitable for safety-critical use.

[Generation dataset](data/evaluation/generation_dataset.json) |
[Saved generation report](data/evaluation/generation_results.json)

## Container Optimization

The Linux backend image was optimized by explicitly selecting
CPU-only PyTorch and removing unnecessary CUDA dependencies.

| Metric                  |  Before |   After | Reduction |
| ----------------------- | ------: | ------: | --------: |
| Image disk usage        | 10.1 GB | 2.27 GB |     77.5% |
| Compressed content size | 3.42 GB |  494 MB |     85.6% |

Measurements were collected during the initial CI build and a
subsequent local Linux container build.

The application uses CPU inference for embeddings and reranking.
LLM generation is handled by an external API, so CUDA is not
required for the current deployment configuration.

## Getting Started

### Prerequisites

- Git
- Python 3.12 and uv
- Docker Engine or Docker Desktop with Docker Compose
- An OpenAI API key with access to the configured generation model
- Internet connectivity for model downloads and LLM requests

### 1. Clone the repository

```bash
git clone https://github.com/FariborzBagherzadeh/industrial-ai-copilot.git
cd industrial-ai-copilot
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and configure the required credentials.

Keep `.env` outside version control.

On Windows CMD:

```cmd
copy .env.example .env
```

On Linux or macOS:

```bash
cp .env.example .env
```

### 3. Install Python dependencies

```bash
uv sync --locked --python 3.12
```

### 4. Start PostgreSQL

```bash
docker compose -f docker-compose.yml up -d db
```

Wait until PostgreSQL is healthy:

```bash
docker compose -f docker-compose.yml ps
```

### 5. Prepare the documents

The repository includes processed sample chunks used during development.

For a new collection, place authorized PDF documents in `data/raw/`
and run:

```bash
uv run python -m industrial_ai_copilot.ingestion
```

```bash
uv run python -m industrial_ai_copilot.chunking --strategy fixed --chunk-size 120 --overlap 20
```

### 6. Build the vector index

```bash
uv run --env-file .env python -m industrial_ai_copilot.retrieval.pgvector_cli index
```

The initial run downloads the embedding model and populates pgvector.

The indexed collection must match the processed chunk file used by
the backend.

### 7. Start the application

```bash
docker compose -f docker-compose.yml -f compose.monitoring.yml -f compose.app.yml up -d --build
```

The first startup may take several minutes while model weights
are downloaded and initialized.

Check the services:

```bash
docker compose -f docker-compose.yml -f compose.monitoring.yml -f compose.app.yml ps
```

## Application Endpoints

| Service                       | Address                            |
| ----------------------------- | ---------------------------------- |
| Web application               | http://localhost:8080              |
| FastAPI Swagger documentation | http://localhost:8000/docs         |
| Liveness endpoint             | http://localhost:8000/health/live  |
| Readiness endpoint            | http://localhost:8000/health/ready |
| Prometheus metrics            | http://localhost:8000/metrics      |
| Prometheus                    | http://localhost:9090              |
| Grafana                       | http://localhost:3000              |

The services are intended for local development and demonstration.

## API Example

POST `/api/v1/ask`

Request:

```json
{
  "question": "What is LinuxCNC?"
}
```

The API returns structured claims, source identifiers, document
names, page numbers, evidence text, token usage, request identifiers
and latency information.

When evidence is insufficient, the system returns an unanswerable
response rather than generating unsupported factual claims.

## Evaluation Commands

Run retrieval evaluation:

```bash
uv run --env-file .env python -m industrial_ai_copilot.evaluation
```

Run generation evaluation:

```bash
uv run --env-file .env python -m industrial_ai_copilot.evaluation.generation
```

Generation evaluation invokes external LLM APIs and may incur costs.
A new evaluation run can overwrite its default output report.

## Testing

Backend:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

The local backend test suite previously reported 102 passed tests
and one skipped database integration test.

Frontend:

```bash
cd frontend
npm ci
npm run lint
npx vitest run
npm run build
```

## Continuous Integration and Delivery

```mermaid
flowchart LR
    G["Git push / pull request"] --> B["Backend checks"]
    G --> F["Frontend checks"]
    B --> D["Docker builds"]
    F --> D
    D --> P["Publish to GHCR on main pushes"]
    P --> L["Local deployment"]
```

GitHub Actions automatically runs linting, formatting checks,
unit tests, frontend builds and Docker image builds.

Successful pushes to the main branch publish backend and frontend
images to GitHub Container Registry with commit-specific SHA tags.

The registry Compose override supports running these prebuilt images
without building from local source code.

## Observability

Prometheus collects:

- HTTP request counts and latency
- Active inference requests
- Retrieval, reranking and generation stage durations
- Answered, abstained and failed requests
- LLM input and output token usage

Grafana provides a visualization interface for monitoring
application performance.

## Project Structure

```text
industrial-ai-copilot/
├── src/industrial_ai_copilot/
│   ├── ingestion/
│   ├── chunking/
│   ├── retrieval/
│   ├── database/
│   ├── rag/
│   ├── evaluation/
│   ├── api/
│   └── observability/
├── frontend/
├── tests/
├── scripts/
├── database/
├── monitoring/
├── data/
├── docs/
├── .github/workflows/
├── Dockerfile
├── docker-compose.yml
├── compose.app.yml
├── compose.monitoring.yml
├── compose.registry.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Limitations and Future Work

- Evaluation datasets are small and not exhaustive.
- CPU-based reranking increases response latency.
- PDF text extraction may lose tables, diagrams and layout information.
- Document indexing is manually initiated.
- Source citation validation does not guarantee semantic correctness.
- The system has no persistent conversational memory.
- API authentication and comprehensive security hardening are
  outside the current project scope.
- Deployment has been demonstrated locally, not on a public
  cloud production environment.

## Author

Fariborz Bagherzadeh

Portfolio project demonstrating applied AI engineering, retrieval
systems, LLM evaluation and software delivery.
