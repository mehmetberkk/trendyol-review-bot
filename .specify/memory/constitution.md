<!--
Sync Impact Report
- Version change: template (unratified) -> 1.0.0
- Modified principles: initial ratification (I-V defined)
- Added sections: Architecture & Stack Constraints, Quality Gates
- Removed sections: none
- Follow-up TODOs: none
-->

# Trendyol RAG Chatbot Constitution

## Core Principles

### I. Layered Architecture & Protocol Boundaries

- Code MUST reside under `src/rag_chatbot/` in strictly separated layers: `core/`, `domain/`, `scraper/`, `rag/`, and `api/`.
- `domain/` MUST contain only pure Pydantic v2 models (`Review`, `ReviewChunk`, `RetrievedChunk`, `ChatRequest`, `ChatResponse`, `Citation`, `IngestStats`) and `typing.Protocol` interfaces (`ReviewScraper`, `ChunkingStrategy`, `VectorStoreRepository`, `LLMClient`).
- Services MUST depend on `Protocol` abstractions injected via FastAPI `Depends`; global mutable singletons and hard-coded clients inside services are FORBIDDEN.

### II. Strict Grounding & Anti-Hallucination (NON-NEGOTIABLE)

- The Turkish system prompt MUST restrict answers strictly to retrieved review chunks; fabricating facts or relying on outside knowledge is FORBIDDEN.
- Every `ChatResponse` MUST attach source citations (`review_id`, `rating`, `snippet`) grounded in the retrieved chunks.
- When retrieved evidence is insufficient or contradictory, the assistant MUST explicitly state in Turkish that the reviews do not provide enough evidence.

### III. Clean Code & Pragmatic Patterns (NON-NEGOTIABLE)

- All functions, methods, and variables MUST use strict Python 3.11+ type hints; functions MUST remain small, single-purpose, and prefer guard clauses over deep nesting.
- Magic strings and magic numbers are FORBIDDEN; use typed constants, `Enum`s, or `pydantic-settings` configuration.
- Design patterns MUST follow YAGNI and stay limited to pragmatic roles: Strategy (`ChunkingStrategy`), Repository (`VectorStoreRepository`), Adapter (`ReviewScraper`, `LLMClient`), and Pipeline/Facade (`IngestionService`, `RagChatService`).

### IV. Decoupled Scraper & Local RAG Pipeline

- `TrendyolReviewScraper` (with CLI entrypoint `scripts/scrape_reviews.py`) MUST stay decoupled from RAG/API layers, enforce polite rate limiting, retries/backoff, pagination, review-ID deduplication, and export normalized JSONL (`data/reviews.jsonl`) supporting 1,000+ reviews.
- Embeddings MUST run locally with Turkish-capable multilingual models (`sentence-transformers` `paraphrase-multilingual-MiniLM-L12-v2` or ChromaDB local embedding) persisted via `ChromaVectorRepository`; paid embedding APIs are FORBIDDEN.
- Generation MUST use `ClaudeLLMClient` (Anthropic async SDK) through a structured Turkish prompt builder.

### V. Offline Testing & Secret Hygiene

- The test suite MUST include at least 12 isolated `pytest` + `pytest-asyncio` tests covering scraper parsing/dedup, chunking logic, RAG grounding/refusal behavior, and FastAPI endpoints (`httpx.AsyncClient`).
- `pytest` MUST pass 100% offline with zero live Trendyol requests and zero real Anthropic API calls, using fakes/mocks injected via FastAPI dependency overrides.
- Secrets MUST NEVER be hardcoded; `ANTHROPIC_API_KEY` and runtime settings MUST load from `.env` via `pydantic-settings` with `.env.example` documented.

## Architecture & Stack Constraints

- **Runtime & API**: Python 3.11+, async FastAPI, Pydantic v2 (`pydantic-settings`), Uvicorn; routes under `/api/v1/` (`/health`, `/ingest`, `/chat`, `/stats`) with Swagger UI at `/docs`.
- **Error Handling & Observability**: `core/` MUST provide structured logging, custom domain exceptions, and RFC 7807 standardized FastAPI exception handlers.
- **UI & Packaging**: Lightweight single-file HTML/Tailwind/JS chat demo at `static/index.html` (no Node/React build step); multi-stage `Dockerfile` + `docker-compose.yml` with persistent volumes for ChromaDB and `data/`.

## Quality Gates

- Every change MUST preserve 100% offline `pytest` pass status, strict typing, and zero secret leaks before merge.
- RAG prompt or retrieval changes MUST be verified against grounding and insufficient-evidence refusal tests.

## Governance

- This constitution supersedes ad-hoc practices; PRs and reviews MUST verify compliance with all principles and quality gates.
- Amendments require an explicit update to this file with SemVer bump: MAJOR (breaking principle removal/redefinition), MINOR (new principle/material expansion), PATCH (clarifications/fixes).

**Version**: 1.0.0 | **Ratified**: 2026-12-07 | **Last Amended**: 2026-12-07
