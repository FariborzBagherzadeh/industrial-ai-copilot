
# Architecture Documentation

## 1. System Context

Industrial AI Copilot is a multilingual question-answering
application for industrial technical documentation.

The system separates document indexing, online inference,
evaluation and application delivery.

## 2. Architectural Overview

```mermaid
flowchart LR
    U["Engineer / Technician"] --> FE["React / Nginx"]
    FE --> API["FastAPI"]
    API --> RAG["RAG Pipeline"]
    RAG --> BM["BM25"]
    RAG --> VS[("PostgreSQL / pgvector")]
    RAG --> CE["Cross-encoder"]
    RAG --> LLM["OpenAI API"]
    API --> P["Prometheus"]
    P --> G["Grafana"]
```

The backend is organized as a modular Python application rather
than independent network services for every retrieval component.

Docker Compose coordinates the backend, frontend, PostgreSQL,
Prometheus and Grafana containers.

## 3. Offline Indexing

```mermaid
flowchart LR
    PDF["PDF documents"] --> LOAD["Page extraction"]
    LOAD --> STORE["Document JSON"]
    STORE --> CHUNK["Chunking"]
    CHUNK --> EMB["E5 embeddings"]
    EMB --> DB[("pgvector")]
    CHUNK --> JSON["Chunk JSON"]
```

Document metadata includes document names, page numbers and
deterministic chunk identifiers.

The initial chunking configuration uses 120 words with 20 words
of overlap.

Fixed-size and sentence-aware chunking strategies are implemented
for experimentation.

The embedding model produces 384-dimensional vectors.

## 4. Online Inference

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as FastAPI
    participant R as Retriever
    participant C as Cross-encoder
    participant L as LLM

    U->>F: Submit question
    F->>A: POST /api/v1/ask
    A->>R: Retrieve candidates
    R-->>A: Ranked chunks
    A->>C: Rerank candidates
    C-->>A: Top results
    A->>L: Question and bounded context
    L-->>A: Structured answer
    A->>A: Validate citation references
    A-->>F: Claims, sources and metrics
    F-->>U: Display answer and evidence
```

### Default configuration

| Parameter                     | Value                 |
| ----------------------------- | --------------------- |
| Chunk size                    | 120 words             |
| Chunk overlap                 | 20 words              |
| Embedding model               | multilingual-e5-small |
| Embedding dimensions          | 384                   |
| Retrieval candidate count     | 20                    |
| RRF rank constant             | 60                    |
| Final reranked results        | 5                     |
| Context token budget          | 2000                  |
| Inference device              | CPU                   |
| Concurrent inference requests | 1                     |

The context budget is separate from the provider-reported input
token usage.

## 5. Architecture Decisions

### ADR-001: Retrieval instead of fine-tuning

Technical manuals contain factual information that should be
traceable to its original source.

RAG allows the system to retrieve relevant documentation at query
time and provide citations without retraining the generation model.

Trade-off: answer quality depends heavily on retrieval quality.

### ADR-002: Multilingual embeddings

The application supports both German and English documentation
and user queries.

A multilingual E5 model enables semantic retrieval across languages.

Trade-off: domain-specific vocabulary and cross-language retrieval
may still produce ranking errors.

### ADR-003: PostgreSQL with pgvector

PostgreSQL stores vector embeddings alongside document metadata.

This avoids introducing a separate vector database service for
the initial project.

Trade-off: larger collections may require additional index tuning,
resource allocation and retrieval benchmarking.

### ADR-004: Hybrid retrieval using RRF

BM25 retrieves lexical matches, while dense retrieval identifies
semantically related passages.

Reciprocal Rank Fusion combines rankings without requiring their
raw scores to share the same scale.

Trade-off: the selected hybrid configuration underperformed
semantic retrieval on the small evaluation dataset.

### ADR-005: Cross-encoder reranking

A cross-encoder jointly evaluates each query-document candidate
pair to improve relevance ranking.

The evaluation demonstrated improved MRR and hit rate.

Trade-off: joint inference increases processing latency.

### ADR-006: Structured generation and citations

The LLM generates structured factual claims associated with
retrieved source identifiers.

The backend validates that citations reference available sources
and supports abstention for insufficient evidence.

Trade-off: valid source identifiers do not prove that the cited
text semantically supports every claim.

### ADR-007: Single inference worker

The backend uses a bounded inference semaphore to limit concurrent
inference and control resource usage.

Models are loaded during the application lifecycle rather than
reinitialized for every request.

Trade-off: concurrent requests may be rejected when the inference
slot is occupied.

### ADR-008: CPU-only inference

Embedding and reranking models execute on CPU for the initial
deployment.

Linux x86-64 containers install CPU-only PyTorch, avoiding CUDA
dependencies and reducing image size.

Trade-off: CPU inference can become a latency bottleneck under
large workloads.

### ADR-009: Separate evaluation layers

Retrieval and generation are evaluated independently.

This makes it possible to distinguish retrieval failures from
generation failures.

Trade-off: the small evaluation datasets limit statistical
confidence and coverage.

### ADR-010: Versioned container delivery

GitHub Actions validates changes, builds Docker images and
publishes release images to GHCR.

The release tags contain Git commit hashes to improve traceability.

Trade-off: commit-specific tags are still mutable registry
references. Immutable digests provide stronger deployment identity.

## 6. Deployment Architecture

```mermaid
flowchart TD
    Browser["Local browser"] -->|8080| NGINX["Frontend / Nginx"]
    NGINX -->|8000| API["Backend"]
    API -->|5432| PG[("PostgreSQL")]
    API --> HF["Cached model weights"]
    API --> DOC["Processed documents"]
    API --> OPENAI["OpenAI API"]
    PROM["Prometheus"] -->|Scrape metrics| API
    GRAF["Grafana"] --> PROM
```

The Compose network allows containers to communicate using
service names.

Named volumes persist PostgreSQL data, model caches and
monitoring data independently of application container updates.

The processed document directory is mounted read-only into the
backend container.

Services are bound to local host ports for demonstration.
The project is not configured for unrestricted public access.

## 7. Reliability and Failure Handling

| Failure                        | Current handling                     |
| ------------------------------ | ------------------------------------ |
| Corrupted PDF                  | Log error and continue batch loading |
| Empty chunk collection         | Reject backend startup               |
| Chunk and database mismatch    | Reject backend startup               |
| Invalid question               | HTTP 422                             |
| Inference capacity exhausted   | HTTP 503                             |
| Database unavailable           | Readiness check fails                |
| Unexpected processing failure  | HTTP 500                             |
| Unsupported citation reference | Citation validation                  |
| Insufficient evidence          | Abstention                           |

## 8. Scalability Considerations

Potential improvements for larger workloads include:

- Incremental ingestion and synchronized index refresh
- Approximate nearest-neighbor retrieval benchmarking
- Query-dependent retrieval strategies
- GPU-based reranking
- Asynchronous inference workers
- Request queuing and load balancing
- Semantic caching
- Larger and independently reviewed evaluation datasets

These are architectural proposals, not implemented features.

## 9. External Dependencies and Safety Boundaries

The application relies on external model distribution and
LLM generation services.

Retrieved documentation excerpts are included in LLM requests.

The application is intended for educational use and technical
documentation assistance. It does not control machinery,
execute maintenance procedures or replace qualified personnel.
